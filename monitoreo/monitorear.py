"""
Monitoreo de un paso de la simulación (lo ejecuta monitoreo.yml después de cada lote).

En el paso k:
  - lote k (recién predicho, SIN target): métricas de sistema (SOLICITUDES), de modelo
    (distribución de predicciones, tasa de alertas, % respaldo) y de datos/deriva (entradas
    que entregó la fuente vs entrenamiento: PSI, KS / chi-cuadrado, faltantes, rangos).
  - lote k-1 (su target ya llegó): métrica técnica (PR-AUC) y de negocio (costo, ahorro frente
    a la regla y frente a no actuar) + deriva conceptual (PR-AUC vs media y desviación de la CV).
Guarda todo en ML.MONITOREO, las alertas en ML.ALERTAS y decide si hay que reentrenar.

Uso:  python -m monitoreo.monitorear --paso 4        (paso 13 = solo el desempeño del lote 12)
"""
from __future__ import annotations

import argparse
import json
import uuid
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from monitoreo.alertas import ALERTAS, UMBRALES, umbrales_desempeno
from monitoreo.deriva import CONTEOS, calcular_deriva, psi
from src import snowflake_io as sf
from src.datos import RAIZ, _cargar_env
from src.operacion import metricas_lote
from src.simulacion import N_LOTES, salida_kestra

CADA_N_LOTES = 6          # reentrenamiento por calendario: cada 6 lotes etiquetados

ACCIONES_DIAGNOSTICO = {
    "sin deriva": "Ninguna: seguir operando",
    "deriva de datos sin impacto": "Registrar y vigilar 2 lotes más; no reentrenar. Si el cambio es real y "
                                   "persiste 3 lotes, actualizar la referencia de monitoreo",
    "deriva de datos con impacto": "Revisar y corregir la fuente primero (ingesta, dbt, Spark). Reentrenar solo si "
                                   "el cambio es real de la demanda; si el costo supera al de la regla, activar el respaldo",
    "deriva conceptual": "Reentrenar con mayor peso a los lotes recientes y comparar challenger vs champion; "
                         "si no mejora, revisar features y definición del target",
}


def _ahora():
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Paso:
    def __init__(self, paso: int):
        self.paso = paso
        self.ref = json.loads((RAIZ / "monitoreo" / "referencia.json").read_text(encoding="utf-8"))
        self.con = sf.conectar()
        self.filas: list[dict] = []
        self.alertas: list[dict] = []
        self.version: int | None = None

    def fila(self, lote, periodo, tipo, metrica, valor, feature=None, umbral=None, nivel=None, detalle=None):
        self.filas.append({"paso": self.paso, "lote": lote, "periodo": periodo, "tipo": tipo, "metrica": metrica,
                           "feature": feature, "valor": None if valor is None or pd.isna(valor) else float(valor),
                           "umbral": umbral, "nivel": nivel, "detalle": detalle,
                           "modelo_version": self.version, "ts": _ahora()})

    def alertar(self, clave, lote, periodo, valor, umbral, feature=None):
        a = ALERTAS[clave]
        self.alertas.append({"id_alerta": str(uuid.uuid4()), "paso": self.paso, "lote": lote, "periodo": periodo,
                             "alerta": clave, "metrica": a.metrica, "feature": feature, "valor": float(valor),
                             "umbral": float(umbral), "ventana": a.ventana, "severidad": a.severidad,
                             "destinatario": a.destinatario, "accion": a.accion,
                             "dispara_reentrenamiento": a.dispara_reentrenamiento,
                             "modelo_version": self.version, "ts": _ahora()})
        print(f"ALERTA [{a.severidad}] lote {lote} ({periodo}) {a.metrica}{' · ' + feature if feature else ''}: "
              f"{valor:.4f} (umbral {a.descripcion_umbral}) -> {a.destinatario}: {a.accion}")

    # ------------------------------------------------------------ lote nuevo
    def lote_nuevo(self, k: int) -> str:
        lote = sf.leer(f"SELECT * FROM {sf.ESQUEMA}.LOTES_SIMULACION WHERE LOTE = {k}", self.con)
        periodo = str(lote["periodo"].iloc[0])
        pred = sf.leer(f"SELECT PROBABILIDAD, DECISION, RESPALDO, MODELO_VERSION FROM {sf.ESQUEMA}.PREDICCIONES "
                       f"WHERE LOTE = {k}", self.con)
        sol = sf.leer(f"SELECT CODIGO_HTTP, LATENCIA_MS FROM {sf.ESQUEMA}.SOLICITUDES "
                      f"WHERE LOTE = {k} AND ENDPOINT LIKE '/predecir%'", self.con)
        if pred.empty:
            raise SystemExit(f"El lote {k} no tiene predicciones en ML.PREDICCIONES (correr produccion_lotes).")
        self.version = int(pred["modelo_version"].mode().iloc[0]) if pred["modelo_version"].notna().any() else None

        # --- sistema
        n = len(sol)
        r4 = float(((sol["codigo_http"] >= 400) & (sol["codigo_http"] < 500)).mean()) if n else 0.0
        r5 = float((sol["codigo_http"] >= 500).mean()) if n else 0.0
        p50, p95 = (np.percentile(sol["latencia_ms"], [50, 95]) if n else (np.nan, np.nan))
        for m, v in [("solicitudes", n), ("predicciones", len(pred)), ("tasa_4xx", r4), ("tasa_5xx", r5),
                     ("latencia_p50_ms", p50), ("latencia_p95_ms", p95)]:
            self.fila(k, periodo, "sistema", m, v)
        if r5 > UMBRALES["errores_5xx"]:
            self.alertar("errores_5xx", k, periodo, r5, UMBRALES["errores_5xx"])
        if r4 > UMBRALES["errores_4xx"]:
            self.alertar("errores_4xx", k, periodo, r4, UMBRALES["errores_4xx"])
        if p95 > UMBRALES["latencia_p95_ms"]:
            self.alertar("latencia_p95", k, periodo, p95, UMBRALES["latencia_p95_ms"])

        # --- modelo (sin target todavía)
        prob = pred["probabilidad"].to_numpy(float)
        tasa = float((pred["decision"] == "alertar").mean())
        resp = float(pred["respaldo"].astype(bool).mean())
        cortes = np.concatenate([[-np.inf], self.ref["score"]["cortes"], [np.inf]])
        psi_score = psi(self.ref["score"]["proporciones"], np.histogram(prob, bins=cortes)[0] / len(prob))
        for m, v in [("prob_media", prob.mean()), ("prob_p10", np.percentile(prob, 10)),
                     ("prob_p50", np.percentile(prob, 50)), ("prob_p90", np.percentile(prob, 90)),
                     ("psi_score", psi_score), ("tasa_alerta", tasa), ("tasa_operacion_normal", 1 - tasa),
                     ("pct_respaldo", resp)]:
            self.fila(k, periodo, "modelo", m, v)
        if not UMBRALES["tasa_alerta_min"] <= tasa <= UMBRALES["tasa_alerta_max"]:
            self.alertar("tasa_alerta", k, periodo, tasa,
                         UMBRALES["tasa_alerta_min"] if tasa < UMBRALES["tasa_alerta_min"] else UMBRALES["tasa_alerta_max"])
        if resp > 0:
            self.alertar("respaldo_en_uso", k, periodo, resp, 0.0)

        # --- datos y deriva (lo que entregó la fuente)
        der = calcular_deriva(lote, self.ref)
        previo = sf.leer(f"SELECT FEATURE, VALOR FROM {sf.ESQUEMA}.MONITOREO WHERE LOTE = {k - 1} "
                         f"AND METRICA = 'psi'", self.con) if k > 1 else pd.DataFrame(columns=["feature", "valor"])
        psi_previo = dict(zip(previo["feature"], previo["valor"]))
        for _, d in der.iterrows():
            f = d["feature"]
            self.fila(k, periodo, "deriva", "psi", d["psi"], f, UMBRALES["psi_alto"], d["nivel_psi"],
                      "calendario: no alerta" if not d["genera_alerta"] else None)
            self.fila(k, periodo, "deriva", f"p_valor_{d['prueba']}", d["p_valor"], f,
                      detalle=f"estadistico={d['estadistico']:.4f}")
            self.fila(k, periodo, "datos", "pct_faltantes", d["pct_faltantes"], f)
            self.fila(k, periodo, "datos", "pct_fuera_rango", d["pct_fuera_rango"], f)
            if d["tipo"] == "categorica" and f in ("cod_canton", "region"):
                self.fila(k, periodo, "datos", "categorias_no_vistas", d["categorias_no_vistas"], f)
            if d["genera_alerta"] and f in CONTEOS:
                if d["psi"] > UMBRALES["psi_alto"]:
                    self.alertar("psi_alto", k, periodo, d["psi"], UMBRALES["psi_alto"], f)
                elif d["psi"] > UMBRALES["psi_moderado"] and psi_previo.get(f, 0) > UMBRALES["psi_moderado"]:
                    self.alertar("psi_moderado", k, periodo, d["psi"], UMBRALES["psi_moderado"], f)
            if d["pct_faltantes"] - d["pct_faltantes_ref"] > UMBRALES["faltantes_pp"]:
                self.alertar("faltantes", k, periodo, d["pct_faltantes"], d["pct_faltantes_ref"] + UMBRALES["faltantes_pp"], f)
            if d["pct_fuera_rango"] > UMBRALES["fuera_rango"]:
                self.alertar("fuera_rango", k, periodo, d["pct_fuera_rango"], UMBRALES["fuera_rango"], f)
            if d["categorias_no_vistas"] > 0:
                self.alertar("categoria_nueva", k, periodo, d["categorias_no_vistas"], 0, f)
        return periodo

    # --------------------------------------------- desempeño del lote anterior
    def desempeno(self, k: int) -> dict:
        datos = sf.leer(f"""
            SELECT p.COD_CANTON, p.FECHA, p.PROBABILIDAD, p.DECISION, p.MODELO_VERSION, p.RESPALDO,
                   l.PERIODO, l.OBJ_N_EMERGENCIAS_T3, l.MEDIA_MISMO_DIA_4S, u.UMBRAL_P90
            FROM {sf.ESQUEMA}.PREDICCIONES p
            JOIN {sf.ESQUEMA}.LOTES_SIMULACION l ON l.LOTE = p.LOTE AND l.COD_CANTON = p.COD_CANTON AND l.FECHA = p.FECHA
            JOIN {sf.ESQUEMA}.UMBRALES_P90 u ON u.COD_CANTON = l.COD_CANTON AND u.DIA_SEMANA = l.DIA_SEMANA_OBJ
            WHERE p.LOTE = {k}""", self.con)
        periodo = str(datos["periodo"].iloc[0])
        y = datos["obj_n_emergencias_t3"] > datos["umbral_p90"]          # target (definición fija del PSet 1)
        regla = datos["media_mismo_dia_4s"].fillna(0) > datos["umbral_p90"]
        m = metricas_lote(y, datos["probabilidad"], regla, alerta=datos["decision"] == "alertar")
        version_lote = int(datos["modelo_version"].mode().iloc[0]) if datos["modelo_version"].notna().any() else None
        for metrica, v in m.items():
            self.fila(k, periodo, "desempeno", metrica, v, detalle=f"version_modelo={version_lote}")
        cv_m, cv_s = self.ref["cv"]["media"], self.ref["cv"]["std"]
        z = (m["pr_auc"] - cv_m["pr_auc"]) / cv_s["pr_auc"]
        self.fila(k, periodo, "deriva_conceptual", "z_pr_auc_vs_cv", z,
                  detalle=f"cv_media={cv_m['pr_auc']:.4f} cv_sd={cv_s['pr_auc']:.4f}")
        u = umbrales_desempeno(self.ref)
        cae = False
        if m["pr_auc"] < u["pr_auc"]:
            self.alertar("pr_auc_bajo", k, periodo, m["pr_auc"], u["pr_auc"]); cae = True
        if m["ahorro_vs_nada"] < u["ahorro_vs_nada"]:
            self.alertar("sin_ahorro", k, periodo, m["ahorro_vs_nada"], u["ahorro_vs_nada"]); cae = True
        cambian = not sf.leer(f"SELECT 1 FROM {sf.ESQUEMA}.ALERTAS WHERE LOTE = {k} AND ALERTA IN "
                              f"('psi_alto', 'psi_moderado', 'categoria_nueva', 'faltantes')", self.con).empty
        diag = {(False, False): "sin deriva", (True, False): "deriva de datos sin impacto",
                (True, True): "deriva de datos con impacto", (False, True): "deriva conceptual"}[(cambian, cae)]
        self.fila(k, periodo, "diagnostico", "diagnostico", 1.0, nivel=diag, detalle=ACCIONES_DIAGNOSTICO[diag])
        print(f"Lote {k} ({periodo}) con target: PR-AUC {m['pr_auc']:.4f} | ahorro vs regla {m['ahorro_vs_regla']:+.1%} "
              f"| ahorro vs no actuar {m['ahorro_vs_nada']:+.1%} | diagnóstico: {diag}")
        return {"metricas": m, "diagnostico": diag, "cae": cae, "periodo": periodo}

    # ------------------------------------------------------------------ guardar
    def guardar(self):
        for t in ("MONITOREO", "ALERTAS"):
            sf.ejecutar(f"DELETE FROM {sf.ESQUEMA}.{t} WHERE PASO = {self.paso}", self.con)
        sf.escribir(pd.DataFrame(self.filas), "MONITOREO", self.con)
        if self.alertas:
            sf.escribir(pd.DataFrame(self.alertas), "ALERTAS", self.con)
        self.con.close()


def main():
    _cargar_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("--paso", type=int, required=True)
    paso = ap.parse_args().paso
    p = Paso(paso)
    sf.crear_tablas(p.con)
    if paso <= N_LOTES:
        p.lote_nuevo(paso)
    res = {"diagnostico": None, "cae": False}
    k_eval = paso - 1
    if k_eval >= 1:
        res = p.desempeno(k_eval)
    p.guardar()

    por_desempeno = res["cae"]
    por_calendario = k_eval >= 1 and k_eval % CADA_N_LOTES == 0 and paso <= N_LOTES
    motivo = ("desempeno: " + ", ".join(a["alerta"] for a in p.alertas if a["dispara_reentrenamiento"])
              if por_desempeno else f"calendario: cada {CADA_N_LOTES} lotes etiquetados" if por_calendario else "")
    reentrenar = (por_desempeno or por_calendario) and paso <= N_LOTES
    print(f"Paso {paso}: {len(p.alertas)} alerta(s); reentrenar={reentrenar} {('(' + motivo + ')') if motivo else ''}")
    salida_kestra(paso=paso, lote_evaluado=k_eval, n_alertas=len(p.alertas), diagnostico=res["diagnostico"],
                  reentrenar=reentrenar, motivo=motivo)


if __name__ == "__main__":
    main()
