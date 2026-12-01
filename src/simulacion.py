"""Replay cronológico. El reloj de observación controla la llegada del target."""
from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from api.esquemas import Solicitud
from api.inferencia import puntuar
from monitoreo.alertas import evaluar
from monitoreo.deriva import comparar
from src.datos import COLUMNAS_X, construir_tabla_modelado
from src.politica import HORIZONTE, INICIO_REPLAY
from src.preparar import cargar, sha_archivo

TRES = timedelta(days=HORIZONTE)
ALERTA = "revisar_refuerzo_preventivo"


def plan_replay():
    comienzo = date.fromisoformat(INICIO_REPLAY)
    for i in range(9):
        primero = comienzo + timedelta(days=20 * i)
        ultimo = primero + timedelta(days=19 if i < 8 else 17)
        yield (f"L{i+1:02d}", primero, ultimo, i == 8)


class Simulacion:
    def __init__(self, almacen, registro, perfil, source="local", ruta=None):
        self.db, self.registro, self.perfil, self.source = almacen, registro, perfil, source
        self.ruta = Path(ruta) if ruta else None
        self.snapshot = None

    def obt(self, primero, ultimo, predictores=False):
        if self.source == "snowflake":
            from src.snow import leer_obt
            return leer_obt(primero, ultimo, predictores=predictores)
        if self.snapshot is None:
            if self.ruta is None or sha_archivo(self.ruta) != self.perfil["manifest"]["dataset_sha256"]:
                raise ValueError("El snapshot local debe corresponder al perfil de entrenamiento")
            self.snapshot = cargar(self.ruta)
        f = self.snapshot.fecha
        obt = self.snapshot.loc[f.between(pd.Timestamp(primero), pd.Timestamp(ultimo))]
        return obt.drop(columns=["obj_n_emergencias_t3", "obj_n_emergencias_t7"]) if predictores else obt

    def producir(self, lote, primero, ultimo, inducir=False, respaldo=False):
        guardado = self.db.obtener("control", f"lote:{lote}")
        if guardado:
            if (guardado["desde"], guardado["hasta"], guardado["inducido"]) != (
                primero.isoformat(), ultimo.isoformat(), inducir
            ):
                raise ValueError("El identificador de lote ya corresponde a otro intervalo")
            return guardado
        if primero > ultimo or (ultimo - primero).days >= 31:
            raise ValueError("El lote debe comprender entre 1 y 31 días")
        if primero <= date.fromisoformat(self.perfil["manifest"]["train_end"]):
            raise ValueError("El lote debe ser posterior al corte de entrenamiento")
        ref = self.registro.actual()
        if ref and ref.sha256 != self.perfil["manifest"]["dataset_sha256"]:
            # El perfil y el P90 de negocio se congelan en el snapshot inicial del replay.
            if ref.fuente != "reentrenamiento":
                raise ValueError("El champion no corresponde al perfil. Prepara el snapshot correcto.")
        obt = self.obt(primero - timedelta(days=28), ultimo, predictores=True)
        tabla = construir_tabla_modelado(obt, HORIZONTE, exigir_target=False)
        tabla = tabla[tabla.fecha.between(pd.Timestamp(primero), pd.Timestamp(ultimo))]
        cobertura = obt[obt.fecha.between(pd.Timestamp(primero), pd.Timestamp(ultimo))]
        if tabla.empty or len(tabla) != len(cobertura) or tabla.fecha.nunique() != (ultimo - primero).days + 1:
            raise ValueError("El lote contiene fechas ausentes o predictores incompletos")
        original = tabla[COLUMNAS_X].copy()
        if inducir:
            # Prueba reproducible de pérdida de señal. Invierte el orden dentro de cada
            # cantón para conservar escalas locales, y desplaza 30% las medias recientes.
            cols = ["prom_4_mismo_dia", "lag_7d", "media_prev_7d"]
            for col in cols:
                tabla[col] = tabla.groupby("cod_canton")[col].transform(lambda s: s.iloc[::-1].to_numpy() * 1.30)
            tabla["tendencia_7_28"] = (tabla["media_prev_7d"] + 1) / (tabla["media_prev_28d"] + 1)
        candidatos = tabla[["fecha", *COLUMNAS_X]].to_dict("records")
        solicitudes = [Solicitud.model_validate({**x, "fecha": x["fecha"].date()}) for x in candidatos]
        ids = [uuid5(NAMESPACE_URL, f"ecu911:{lote}:{s.fecha}:{s.cod_canton}").hex for s in solicitudes]
        filas = puntuar([s.model_dump(exclude={"fecha"}) for s in solicitudes], [s.fecha for s in solicitudes],
                        ref, self.perfil, motivo="interruptor_respaldo" if respaldo else None, lote=lote, ids=ids)
        # Medimos la regla sin alteración para comparar con el proceso humano habitual.
        for row, prom in zip(filas, original["prom_4_mismo_dia"]):
            p90 = row["p90_referencia"]
            row["decision_baseline"] = bool(prom > p90) if p90 is not None else None
        datos = {"lote": lote, "desde": primero.isoformat(), "hasta": ultimo.isoformat(),
                 "madura": (ultimo + TRES).isoformat(), "filas": len(filas), "inducido": inducir,
                 "version": filas[0]["version_modelo"], "run_id": filas[0]["run_id"]}
        self.db.transaccion([
            ("predicciones", [(p["id_prediccion"], p) for p in filas], False),
            ("control", [(f"lote:{lote}", datos)], False),
        ])
        return self.db.obtener("control", f"lote:{lote}")

    def monitorear(self, lote, observado):
        meta = self.db.obtener("control", f"lote:{lote}")
        if not meta:
            raise ValueError("Lote desconocido")
        previo = self.db.obtener("monitoreo", lote)
        if previo and previo["maduro"]:
            return previo
        filas = [p for p in self.db.leer("predicciones") if p["lote"] == lote]
        deriva = comparar(self.perfil["features"], pd.DataFrame([p["entradas"] for p in filas]))
        maduro = observado >= date.fromisoformat(meta["madura"])
        if maduro:
            desde = date.fromisoformat(meta["desde"]) + TRES
            hasta = date.fromisoformat(meta["hasta"]) + TRES
            targets = self.obt(desde, hasta, predictores=True)
            mapa = {(x.cod_canton, x.fecha.date().isoformat()): int(x.n_emergencias)
                    for x in targets.itertuples(index=False)}
            maduras = []
            for p in filas:
                clave = (p["entradas"]["cod_canton"], p["fecha_objetivo"])
                volumen = mapa.get(clave)
                ref = p["p90_referencia"]
                if volumen is None or ref is None:
                    continue
                p["target"] = int(volumen > ref)
                p["target_observado_el"] = observado.isoformat()
                maduras.append(p)
        else:
            maduras = []
        desempeno = resumen(maduras)
        scores = [f["probabilidad"] for f in filas if f["probabilidad"] is not None]
        bins = np.histogram(scores, bins=np.linspace(0, 1, 11))[0].tolist()
        http = [r for r in self.db.leer("http") if meta["desde"] <= r["fecha"] <= meta["hasta"]]
        latencias = [p["latencia_ms"] for p in filas]
        errores = sum(r["status"] >= 500 for r in http)
        sistema = {"volumen": len(filas), "p50_ms": float(np.median(latencias)),
                   "p95_ms": float(np.percentile(latencias, 95)), "solicitudes_http": len(http),
                   "tasa_4xx": sum(400 <= r["status"] < 500 for r in http) / len(http) if http else None,
                   "tasa_5xx": errores / len(http) if http else None,
                   "tasa_respaldo": sum(p["respaldo"] for p in filas) / len(filas)}
        anteriores = sorted((m for m in self.db.leer("monitoreo") if m["maduro"] and m["hasta"] < meta["desde"]),
                            key=lambda m: m["hasta"])
        completo = maduro and len(maduras) == len(filas)
        diagnostico, caida, gatillo, alertas = evaluar(lote, deriva, desempeno if completo else {}, sistema, anteriores)
        regiones = {r: resumen([p for p in maduras if p["entradas"]["region"] == r])
                    for r in sorted({p["entradas"]["region"] for p in maduras})}
        if not completo:
            diagnostico = "deriva_pendiente" if diagnostico == "deriva_sin_impacto" else "target_pendiente"
        registro = {**meta, "observado": observado.isoformat(), "maduro": completo,
                    "cobertura_target": len(maduras) / len(filas), "sistema": sistema,
                    "desempeno": desempeno, "deriva": deriva, "histograma": bins, "subgrupos": regiones,
                    "tasas_decision": {d: sum(p["decision"] == d for p in filas) / len(filas)
                                       for d in ("revisar_refuerzo_preventivo", "mantener_planificacion",
                                                 "revision_manual_sin_datos")},
                    "diagnostico": diagnostico, "caida": caida, "disparar_reentreno": gatillo}
        marca = datetime.now(timezone.utc).isoformat()
        for a in alertas:
            a["timestamp"] = marca
        self.db.transaccion([
            ("predicciones", [(p["id_prediccion"], p) for p in maduras], True),
            ("monitoreo", [(lote, registro)], True),
            ("alertas", [(a["id"], a) for a in alertas], False),
        ])
        return registro


def resumen(filas):
    if not filas:
        return {"evaluadas": 0, "positivos": 0, "pr_auc": None, "reduccion_fn": None}
    y = np.array([r["target"] for r in filas], dtype=bool)
    alerta = np.array([r["decision"] == ALERTA for r in filas])
    regla = np.array([bool(r["decision_baseline"]) for r in filas])
    fn, fn_regla = int(np.sum(y & ~alerta)), int(np.sum(y & ~regla))
    scores = [r["probabilidad"] for r in filas]
    ap = float(average_precision_score(y, scores)) if y.any() and all(x is not None for x in scores) else None
    return {"evaluadas": len(filas), "positivos": int(y.sum()), "pr_auc": ap,
            "fn_modelo": fn, "fn_baseline": fn_regla, "fn_no_actuar": int(y.sum()),
            "fp_modelo": int(np.sum(~y & alerta)), "fp_baseline": int(np.sum(~y & regla)),
            "tasa_alerta": float(alerta.mean()), "tasa_alerta_baseline": float(regla.mean()),
            "precision": float(y[alerta].mean()) if alerta.any() else None,
            "reduccion_fn": 1 - fn / fn_regla if fn_regla else None}
