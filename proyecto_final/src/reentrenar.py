"""Reentrenamiento: disparador, ventana de datos, challenger, regla de promoción y decisión humana.

Separación: la lógica pura (disparador, ventana, métricas, regla) recibe DataFrames/dicts; la E/S
(MLflow, Snowflake) entra como parámetros (`cliente`, `io`, `registrar`, ...) que las pruebas
reemplazan por fakes. Los imports pesados (sklearn, mlflow, snowflake) son locales a las funciones:
el contenedor de `monitoreo` importa este módulo solo por `debe_reentrenar` y no los instala.

Decisiones (spec §4, §7.6, §7.9, §8b):
- Métrica de negocio = tasa de FN con el umbral de producción = FN / positivos del lote (comparable
  entre lotes y pliegues de CV, que tienen distinto tamaño y prevalencia).
- Disparador por desempeño: en los últimos `n` lotes madurados (consecutivos) PR-AUC < media CV − k·desv
  o tasa de FN > media OOF + k·desv (k = 2, la misma convención que la alerta de concepto). Por
  calendario: cada `cada_k` lotes procesados. Ambos cuentan solo lotes posteriores al último
  reentrenamiento (`desde_lote`). La deriva de datos sola nunca dispara.
- Ventana: entrenamiento del PSet 3 (t y t+h < 2026-03-01, mismas filas que el champion) + lotes de
  producción con target ya revelado (todo o nada por lote), con peso mayor en los `n_recientes` más
  recientes. El lote madurado más reciente se retiene para comparar champion y challenger (ninguno
  lo vio).
- Regla de promoción: promover si tasa_fn(champion) − tasa_fn(challenger) > desv entre pliegues de
  la tasa de FN en la CV del PSet 3. Es una RECOMENDACIÓN: el flow se pausa y una persona decide.
- Estado en ECU911.PRODUCCION.REENTRENAMIENTOS (una fila por evento, se agrega, nunca se edita):
  disparado (monitoreo) -> pendiente (challenger evaluado) -> promovido | rechazado | fallido.
  Mientras la última fila de un horizonte sea `disparado` o `pendiente` no se vuelve a disparar.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from src.io_snowflake import ESQUEMA, SCHEMA_PRODUCCION

RAIZ = Path(__file__).resolve().parents[1]
INICIO_PRODUCCION = pd.Timestamp("2026-03-01")   # primer día de producción = inicio del hold-out del PSet 3
HIPERPARAMETROS_HGB = {"learning_rate": float, "max_leaf_nodes": int, "min_samples_leaf": int,
                       "l2_regularization": float, "max_features": float, "max_iter": int}
ABIERTOS = {"disparado", "pendiente"}
COLS_REENTRENAMIENTOS = ["lote_id", "h", "version_challenger", "version_champion_previa", "motivo_disparo",
                         "metricas", "decision", "decidido_por", "motivo_decision", "ts"]
DDL_REENTRENAMIENTOS = ("LOTE_ID VARCHAR, H NUMBER, VERSION_CHALLENGER VARCHAR, VERSION_CHAMPION_PREVIA VARCHAR, "
                        "MOTIVO_DISPARO VARCHAR, METRICAS VARCHAR, DECISION VARCHAR, DECIDIDO_POR VARCHAR, "
                        "MOTIVO_DECISION VARCHAR, TS TIMESTAMP_NTZ")
AVISO_DESV = ("la desviación de la métrica de negocio no está calculada en monitoreo/config_alertas.yml "
              "(reentrenamiento.negocio); ejecutar: python scripts/calcular_desv_negocio.py")


def nombre_modelo(h: int) -> str:
    prefijo = "ecu911-prueba" if SCHEMA_PRODUCCION == "PRODUCCION_PRUEBA" else "ecu911"
    return f"{prefijo}-t{h}-modelo"


# ---------------------------------------------------------------------------
# Métrica de negocio
# ---------------------------------------------------------------------------
def tasa_fn(y, score, umbral: float) -> float:
    """FN / positivos con el umbral de producción (NaN si no hay positivos)."""
    y = np.asarray(y).astype(int)
    pos = int(y.sum())
    if pos == 0:
        return float("nan")
    return float(((np.asarray(score) < umbral) & (y == 1)).sum() / pos)


def desv_negocio_desde_oof(oof: pd.DataFrame, umbral: float) -> float:
    """Desviación (poblacional, como pr_auc_cv_std) entre pliegues de la tasa de FN en los OOF."""
    tasas = oof.groupby("fold").apply(lambda g: tasa_fn(g["y"], g["score"], umbral), include_groups=False)
    return float(np.std(tasas.to_numpy(dtype=float)))


def media_negocio_desde_oof(oof: pd.DataFrame, umbral: float) -> float:
    tasas = oof.groupby("fold").apply(lambda g: tasa_fn(g["y"], g["score"], umbral), include_groups=False)
    return float(np.mean(tasas.to_numpy(dtype=float)))


def metricas_evaluacion(y, score, umbral: float, alertas_regla: int) -> dict:
    """PR-AUC, FN, tasa de FN y alertas con el umbral de producción, y FN a igual número de alertas
    que la regla de negocio (las `alertas_regla` filas de mayor score; informativo, spec §8b)."""
    from sklearn.metrics import average_precision_score

    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype=float)
    alerta = score >= umbral
    top = np.zeros(len(y), bool)
    if alertas_regla > 0:
        top[np.argsort(-score, kind="stable")[:alertas_regla]] = True
    pos = int(y.sum())
    return {"pr_auc": float(average_precision_score(y, score)) if pos else float("nan"),
            "positivos": pos, "filas": int(len(y)), "alertas": int(alerta.sum()),
            "fn": int(((y == 1) & ~alerta).sum()), "tasa_fn": tasa_fn(y, score, umbral),
            "fn_igual_alertas_regla": int(((y == 1) & ~top).sum())}


def regla_promocion(m_champion: dict, m_challenger: dict, desv_cv_negocio: float | None) -> tuple[bool, str]:
    """Promover si la tasa de FN del challenger mejora la del champion en MÁS de una desviación."""
    if desv_cv_negocio is None or (isinstance(desv_cv_negocio, float) and math.isnan(desv_cv_negocio)):
        raise ValueError(AVISO_DESV)
    mejora = m_champion["tasa_fn"] - m_challenger["tasa_fn"]
    detalle = (f"tasa_fn champion {m_champion['tasa_fn']:.4f} vs challenger {m_challenger['tasa_fn']:.4f}: "
               f"mejora {mejora:+.4f}, desviación CV {desv_cv_negocio:.4f}")
    if mejora > desv_cv_negocio:
        return True, f"promover: la mejora supera una desviación ({detalle})"
    return False, f"rechazar: la mejora no supera una desviación ({detalle})"


# ---------------------------------------------------------------------------
# Disparador
# ---------------------------------------------------------------------------
def umbrales_disparo(config: dict, h: int) -> tuple[float, float]:
    """(piso de PR-AUC, techo de tasa de FN) = media ∓ k·desv de la CV del champion."""
    c = config["concepto"]
    cv = c["cv"][h]
    r = config["reentrenamiento"]
    neg = r["negocio"][h]
    if neg.get("tasa_fn_media") is None or neg.get("tasa_fn_desv") is None:
        raise ValueError(AVISO_DESV)
    return (cv["media"] - c["k_desviaciones"] * cv["desv"],
            neg["tasa_fn_media"] + r["k_desviaciones_fn"] * neg["tasa_fn_desv"])


def debe_reentrenar(historial: pd.DataFrame, h: int, n: int = 2, umbral: float | None = None,
                    cada_k: int = 8, *, umbral_fn: float | None = None,
                    desde_lote: str | None = None) -> tuple[bool, str]:
    """`historial`: filas de MONITOREO (lote_id, h, tipo, metrica, valor). Lotes procesados = los que
    tienen métricas de datos (`datos/filas`); madurados = los que tienen `desempeno`.
    `umbral` = piso de PR-AUC; `umbral_fn` = techo de tasa de FN; `desde_lote` = lote del último
    reentrenamiento (solo cuentan lotes posteriores)."""
    if umbral is None or umbral_fn is None:
        raise ValueError("debe_reentrenar necesita umbral (PR-AUC) y umbral_fn (tasa de FN); "
                         "ver umbrales_disparo y " + AVISO_DESV)
    hist = historial[historial["h"] == h]
    if desde_lote is not None:
        hist = hist[hist["lote_id"] > desde_lote]

    des = hist[hist["tipo"] == "desempeno"].pivot_table(index="lote_id", columns="metrica", values="valor",
                                                        aggfunc="last").sort_index()
    if n > 0 and len(des) >= n and {"pr_auc", "positivos", "fn_modelo"} <= set(des.columns):
        ult = des.tail(n)
        tasa = ult["fn_modelo"] / ult["positivos"].where(ult["positivos"] > 0)
        malo_pr = ult["pr_auc"] < umbral
        malo_fn = tasa > umbral_fn
        if (malo_pr | malo_fn).all():
            partes = [f"{l} (pr_auc={p:.4f}{'<' if mp else '>='}{umbral:.4f}, "
                      f"tasa_fn={t:.4f}{'>' if mf else '<='}{umbral_fn:.4f})"
                      for l, p, t, mp, mf in zip(ult.index, ult["pr_auc"], tasa, malo_pr, malo_fn)]
            return True, f"desempeno: {n} lotes madurados consecutivos bajo el umbral: " + "; ".join(partes)

    procesados = sorted(hist.loc[(hist["tipo"] == "datos") & (hist["metrica"] == "filas"), "lote_id"].unique())
    desde = f" desde {desde_lote}" if desde_lote else ""
    if cada_k > 0 and len(procesados) >= cada_k:
        return True, (f"calendario: {len(procesados)} lotes procesados{desde} "
                      f"({procesados[0]}-{procesados[-1]}), cada {cada_k}")
    return False, f"sin disparo: {len(des)} lotes madurados y {len(procesados)} procesados{desde}"


def hay_reentrenamiento_abierto(reentrenamientos: pd.DataFrame, h: int) -> bool:
    """True si la última fila de REENTRENAMIENTOS del horizonte está `disparado` o `pendiente`."""
    if reentrenamientos is None or reentrenamientos.empty:
        return False
    r = reentrenamientos[reentrenamientos["h"].astype(int) == h]
    if r.empty:
        return False
    return bool(r.sort_values("ts", kind="stable")["decision"].iloc[-1] in ABIERTOS)


def ultimo_lote_reentrenamiento(reentrenamientos: pd.DataFrame, h: int) -> str | None:
    if reentrenamientos is None or reentrenamientos.empty:
        return None
    r = reentrenamientos[reentrenamientos["h"].astype(int) == h]["lote_id"].dropna()
    r = r[r.astype(str) != ""]
    return str(r.max()) if len(r) else None


def fila_reentrenamiento(h: int, decision: str, *, lote_id: str | None = None, version_challenger: str = "",
                         version_champion_previa: str = "", motivo_disparo: str = "", metricas: dict | str = "",
                         decidido_por: str = "", motivo_decision: str = "") -> dict:
    return {"lote_id": lote_id or "", "h": int(h), "version_challenger": str(version_challenger or ""),
            "version_champion_previa": str(version_champion_previa or ""), "motivo_disparo": motivo_disparo,
            "metricas": metricas if isinstance(metricas, str) else json.dumps(metricas, ensure_ascii=False),
            "decision": decision, "decidido_por": decidido_por, "motivo_decision": motivo_decision,
            "ts": pd.Timestamp.now(tz="UTC").tz_localize(None)}


# ---------------------------------------------------------------------------
# Ventana de entrenamiento
# ---------------------------------------------------------------------------
def lotes_con_target(lotes: pd.DataFrame, hoy: pd.Timestamp | None = None) -> list[str]:
    """Lotes cuyo target llegó COMPLETO (todo o nada): todas sus filas con n_obj y, si se da `hoy`,
    con fecha_obj <= hoy."""
    if lotes.empty:
        return []
    ok = lotes["n_obj"].notna()
    if hoy is not None:
        ok &= lotes["fecha_obj"] <= pd.Timestamp(hoy)
    completo = ok.groupby(lotes["lote_id"]).all()
    return sorted(completo[completo].index.tolist())


def separar_lote_evaluacion(lotes: pd.DataFrame, hoy: pd.Timestamp | None = None
                            ) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """(lotes para la ventana, lote de evaluación, su id): retiene el lote madurado más reciente."""
    maduros = lotes_con_target(lotes, hoy)
    if not maduros:
        raise ValueError("no hay lotes de producción con target revelado para evaluar al challenger")
    ultimo = maduros[-1]
    es_ultimo = (lotes["lote_id"] == ultimo).to_numpy()
    return lotes[~es_ultimo], lotes[es_ultimo].reset_index(drop=True), ultimo


def armar_ventana(train_base: pd.DataFrame, lotes_etiquetados: pd.DataFrame, peso_recientes: float = 3.0,
                  n_recientes: int = 8, *, hoy: pd.Timestamp | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    """Entrenamiento base (peso 1) + lotes con target completo (peso 1; los `n_recientes` más recientes,
    `peso_recientes`). Necesita `y` (etiqueta con el P90 fijo) y, en los lotes, n_obj y fecha_obj.
    Devuelve (ventana con COLUMNAS_X + y + lote_id [NaN en la base], sample_weight)."""
    from src.datos import COLUMNAS_X

    cols = COLUMNAS_X + ["y"]
    maduros = lotes_con_target(lotes_etiquetados, hoy)
    recientes = set(maduros[-n_recientes:]) if n_recientes > 0 else set()
    prod = lotes_etiquetados[lotes_etiquetados["lote_id"].isin(maduros)]
    base = train_base[cols].assign(lote_id=np.nan)
    ventana = pd.concat([base, prod[cols + ["lote_id"]]], ignore_index=True)
    w = np.where(ventana["lote_id"].isin(recientes), float(peso_recientes), 1.0).astype(float)
    return ventana, w


def hiperparametros_desde_run(params: dict) -> dict:
    """Hiperparámetros del HistGradientBoosting desde los params (texto) del run del champion."""
    return {k: tipo(float(params[k])) if tipo is int else tipo(params[k]) for k, tipo in HIPERPARAMETROS_HGB.items()}


def verificar_no_visto(lote_eval: str, lote_max_champion: str | None) -> None:
    """El champion no debe haber entrenado con el lote de evaluación (None = champion original)."""
    if lote_max_champion is not None and str(lote_max_champion) >= str(lote_eval):
        raise ValueError(f"el champion entrenó hasta {lote_max_champion}: el lote {lote_eval} no es "
                         "nuevo para él; esperar a que madure un lote posterior")


def huella(df: pd.DataFrame) -> str:
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes()).hexdigest()


# ---------------------------------------------------------------------------
# Config: valores de negocio calculados con los OOF (scripts/calcular_desv_negocio.py)
# ---------------------------------------------------------------------------
def actualizar_config_negocio(texto: str, valores: dict[int, tuple[float, float]]) -> str:
    """Reescribe solo las líneas `    3: {tasa_fn_media: ..., tasa_fn_desv: ...}` (conserva comentarios)."""
    for h, (media, desv) in valores.items():
        patron = re.compile(rf"^(\s+{h}: )\{{tasa_fn_media: [^,]+, tasa_fn_desv: [^}}]+\}}(.*)$", re.M)
        nueva = (rf"\g<1>{{tasa_fn_media: {media:.5f}, tasa_fn_desv: {desv:.5f}}}"
                 "   # calculado con scripts/calcular_desv_negocio.py")
        texto, n = patron.subn(nueva, texto)
        if n != 1:
            raise ValueError(f"no se encontró la línea de negocio para h={h} en config_alertas.yml")
    return texto


# ---------------------------------------------------------------------------
# E/S: Snowflake
# ---------------------------------------------------------------------------
def _IOSnowflake():
    from src.simulacion import IOSnowflake
    return IOSnowflake


class IOReentrenamiento:
    """Lecturas para la ventana/evaluación y escritura de REENTRENAMIENTOS (las pruebas usan un fake)."""

    def __init__(self, base=None):
        self._io = base or _IOSnowflake()()

    def consultar(self, sql, params=()):
        return self._io.consultar(sql, params)

    def leer_train_base(self, h: int) -> pd.DataFrame:
        """Filas de entrenamiento del champion desde la OBT de Snowflake (t y t+h < 2026-03-01),
        etiquetadas con el P90 fijo. Con ECU911_TRAIN_BASE=<parquet> usa ese snapshot local."""
        from src.datos import TABLA_ORIGEN, _tipar, cargar_snapshot, COLUMNAS_OBT, construir_tabla_modelado
        ruta = os.getenv("ECU911_TRAIN_BASE")
        if ruta:
            obt = cargar_snapshot(Path(ruta))
        else:
            desde = self._io.consultar(
                f"SELECT MIN(FECHA) AS FECHA FROM {TABLA_ORIGEN}")["fecha"].iloc[0]
            if pd.isna(desde) or desde >= INICIO_PRODUCCION:
                raise ValueError("La OBT no contiene historia previa a producción")
            # Acotar las descargas evita depender de una respuesta de cientos de miles de filas.
            limites = [desde, *pd.date_range(desde, INICIO_PRODUCCION, freq="QS"), INICIO_PRODUCCION]
            obt = pd.concat([
                self._io.consultar(
                    f"SELECT {', '.join(COLUMNAS_OBT)} FROM {TABLA_ORIGEN} "
                    "WHERE FECHA >= %s AND FECHA < %s",
                    (ini.date(), fin.date()))
                for ini, fin in zip(limites, limites[1:]) if ini < fin
            ], ignore_index=True)
            obt = _tipar(obt[COLUMNAS_OBT])
        tabla = construir_tabla_modelado(obt, h)
        del obt
        train = tabla[(tabla["fecha"] < INICIO_PRODUCCION) & (tabla["fecha_obj"] < INICIO_PRODUCCION)]
        train = train.reset_index(drop=True)
        train["y"] = _etiquetar(train, h)
        return train

    def _lotes_maduros(self, h: int) -> list[str]:
        df = self.consultar(f"SELECT DISTINCT LOTE_ID FROM {ESQUEMA}.EVALUACION WHERE H = %s", (h,))
        return sorted(df["lote_id"].tolist())

    def leer_lotes_etiquetados(self, h: int) -> tuple[pd.DataFrame, pd.Timestamp]:
        """Features (LOTES) + n_obj (LOTES_TARGET) de los lotes ya evaluados (EVALUACION solo tiene
        lotes maduros, todo o nada) y `hoy` = fecha máxima del último lote procesado."""
        maduros = self._lotes_maduros(h)
        hoy = self.consultar(f"SELECT MAX(FECHA) AS FECHA FROM {ESQUEMA}.LOTES WHERE H = %s AND LOTE_ID IN "
                             f"(SELECT DISTINCT LOTE_ID FROM {ESQUEMA}.LOTES_ENVIOS WHERE H = %s)",
                             (h, h))["fecha"].iloc[0]
        if not maduros:
            return pd.DataFrame(columns=["lote_id", "n_obj", "fecha_obj", "y"]), hoy
        return self._lotes_con_target(h, maduros), hoy

    def _lotes_con_target(self, h: int, lotes: list[str]) -> pd.DataFrame:
        marcas = ", ".join(["%s"] * len(lotes))
        df = self.consultar(
            f"SELECT l.*, t.N_OBJ FROM {ESQUEMA}.LOTES l LEFT JOIN {ESQUEMA}.LOTES_TARGET t "
            f"ON t.LOTE_ID = l.LOTE_ID AND t.H = l.H AND t.COD_CANTON = l.COD_CANTON AND t.FECHA = l.FECHA "
            f"WHERE l.H = %s AND l.LOTE_ID IN ({marcas}) ORDER BY l.LOTE_ID, l.COD_CANTON, l.FECHA", (h, *lotes))
        df["cod_canton"] = df["cod_canton"].astype(str)
        df["y"] = _etiquetar(df, h)
        return df

    def leer_lote_evaluacion(self, h: int, lote_id: str) -> pd.DataFrame:
        """Lote retenido con y (P90 fijo) y la decisión de la regla de negocio."""
        from src.produccion import cargar_p90, regla_respaldo
        df = self._lotes_con_target(h, [lote_id])
        df["decision_regla"] = regla_respaldo(df, cargar_p90(RAIZ / "api" / "p90_entrenamiento.csv"), h)[
            "decision"].to_numpy()
        return df

    def leer_reentrenamientos(self, h: int) -> pd.DataFrame:
        self._io._ejecutar(f"CREATE TABLE IF NOT EXISTS {ESQUEMA}.REENTRENAMIENTOS ({DDL_REENTRENAMIENTOS})")
        return self.consultar(f"SELECT * FROM {ESQUEMA}.REENTRENAMIENTOS WHERE H = %s ORDER BY TS", (h,))

    def registrar_reentrenamiento(self, fila: dict) -> None:
        registrar_reentrenamiento_sf(self._io._conexion, fila)


def registrar_reentrenamiento_sf(conexion: Callable[[], object], fila: dict) -> None:
    """Agrega una fila a REENTRENAMIENTOS (la usan también el monitoreo y el manejador de errores)."""
    con = conexion()
    try:
        cur = con.cursor()
        cur.execute(f"CREATE TABLE IF NOT EXISTS {ESQUEMA}.REENTRENAMIENTOS ({DDL_REENTRENAMIENTOS})")
        cols = COLS_REENTRENAMIENTOS
        cur.execute(f"INSERT INTO {ESQUEMA}.REENTRENAMIENTOS ({', '.join(c.upper() for c in cols)}) "
                    f"VALUES ({', '.join(['%s'] * len(cols))})",
                    tuple(str(fila[c]) if c == "ts" else fila[c] for c in cols))
    finally:
        con.close()


def _etiquetar(df: pd.DataFrame, h: int) -> np.ndarray:
    from src.lotes import etiquetar_produccion
    from src.produccion import cargar_p90
    return etiquetar_produccion(df, cargar_p90(RAIZ / "api" / "p90_entrenamiento.csv"), h)


# ---------------------------------------------------------------------------
# E/S: MLflow
# ---------------------------------------------------------------------------
def _cliente():
    from mlflow import MlflowClient
    return MlflowClient()


def _registrar_modelo(uri: str, nombre: str) -> str:
    import mlflow
    return str(mlflow.register_model(uri, nombre).version)


def _cargar_modelo(nombre: str, version: str):
    import mlflow.sklearn
    return mlflow.sklearn.load_model(f"models:/{nombre}/{version}")


def _configurar():
    from src.experimento import configurar_mlflow
    experimento = "ecu911-prueba-desempeno" if SCHEMA_PRODUCCION == "PRODUCCION_PRUEBA" else None
    configurar_mlflow(experimento=experimento)


def desv_cv_negocio(h: int, cliente=None, descargar: Callable[[str], pd.DataFrame] | None = None
                    ) -> tuple[float, float]:
    """(media, desv) entre pliegues de la tasa de FN con UMBRALES[h], desde el `oof.parquet` de la
    corrida de tuning del champion (tag `run_tuning` de su run final)."""
    from src.produccion import UMBRALES
    cliente = cliente or _cliente()
    if descargar is None:
        def descargar(run_id):
            import mlflow
            return pd.read_parquet(mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="oof.parquet"))
    mv = cliente.get_model_version_by_alias(nombre_modelo(h), "champion")
    run_tuning = cliente.get_run(mv.run_id).data.tags["run_tuning"]
    oof = descargar(run_tuning)
    return media_negocio_desde_oof(oof, UMBRALES[h]), desv_negocio_desde_oof(oof, UMBRALES[h])


def desv_desde_config(h: int, ruta: Path | None = None) -> float | None:
    import yaml
    ruta = ruta or RAIZ / "monitoreo" / "config_alertas.yml"
    cfg = yaml.safe_load(Path(ruta).read_text(encoding="utf-8"))
    return cfg["reentrenamiento"]["negocio"][h]["tasa_fn_desv"]


# ---------------------------------------------------------------------------
# Orquestación
# ---------------------------------------------------------------------------
def reentrenar(h: int, motivo: str, *, io=None, cliente=None, registrar=None, registrar_modelo=None,
               configurar=None, peso_recientes: float = 3.0, n_recientes: int = 8,
               lote_disparo: str = "") -> str:
    """Entrena el challenger con la ventana (sin el lote retenido), lo registra en MLflow
    (fase=reentrenamiento) y le pone el alias `challenger`. Devuelve la versión. No toca `champion`."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    from src.datos import COLUMNAS_X, SEED, TABLA_ORIGEN
    from src.pipeline import construir_pipeline

    (configurar or _configurar)()
    io = io or IOReentrenamiento()
    cliente = cliente or _cliente()
    if registrar is None:
        from src.experimento import registrar_corrida as registrar
    registrar_modelo = registrar_modelo or _registrar_modelo
    nombre = nombre_modelo(h)

    champ = cliente.get_model_version_by_alias(nombre, "champion")
    run_champ = cliente.get_run(champ.run_id)
    familia = run_champ.data.tags.get("familia", "boosting")
    if familia != "boosting":
        raise ValueError(f"el champion es '{familia}'; el reentrenamiento asume HistGradientBoosting")
    hp = hiperparametros_desde_run(run_champ.data.params)

    lotes, hoy = io.leer_lotes_etiquetados(h)
    para_ventana, _, lote_eval = separar_lote_evaluacion(lotes, hoy)
    base = io.leer_train_base(h)
    ventana, w = armar_ventana(base, para_ventana, peso_recientes, n_recientes, hoy=hoy)
    del base, lotes
    lotes_ventana = sorted(ventana["lote_id"].dropna().unique().tolist())

    pipe = construir_pipeline(HistGradientBoostingClassifier(random_state=SEED, **hp), escalar=False)
    pipe.fit(ventana[COLUMNAS_X], ventana["y"].to_numpy(dtype=int), modelo__sample_weight=w)

    meta = {"tabla_origen": f"{TABLA_ORIGEN} (t<{INICIO_PRODUCCION.date()}) + {ESQUEMA}.LOTES/LOTES_TARGET",
            "fecha_corte": str(pd.Timestamp(hoy).date()), "sha256": huella(ventana), "filas": int(len(ventana))}
    tags = {"motivo": motivo, "lote_evaluacion": lote_eval, "lote_disparo": lote_disparo,
            "lote_max_ventana": lotes_ventana[-1] if lotes_ventana else "",
            "lotes_ventana": ",".join(lotes_ventana), "version_champion_base": str(champ.version),
            "run_tuning": run_champ.data.tags.get("run_tuning", ""), "rol": "challenger"}
    run_id = registrar(f"reentrenamiento_t{h}_{lote_eval}", "reentrenamiento", familia, h, hp, None, meta,
                       pipeline=pipe, X_ejemplo=ventana[COLUMNAS_X].sample(min(200, len(ventana)), random_state=SEED),
                       tags_extra=tags,
                       metricas_extra={"peso_recientes": peso_recientes, "n_recientes": n_recientes,
                                       "filas_produccion": int(ventana["lote_id"].notna().sum())})
    del pipe, ventana, w
    gc.collect()

    version = str(registrar_modelo(f"runs:/{run_id}/modelo", nombre))
    cliente.set_registered_model_alias(nombre, "challenger", version)
    for k in ("motivo", "lote_evaluacion", "lote_max_ventana", "lote_disparo"):
        cliente.set_model_version_tag(nombre, version, k, tags[k])
    cliente.set_model_version_tag(nombre, version, "horizonte", f"t{h}")
    return version


def evaluar(h: int, version: str, *, io=None, cliente=None, cargar_modelo=None,
            desv: float | None = None) -> dict:
    """Champion vs challenger en el lote retenido (ninguno lo vio); aplica la regla de promoción como
    recomendación y agrega la fila `pendiente` a REENTRENAMIENTOS. No mueve aliases."""
    from src.datos import COLUMNAS_X
    from src.produccion import UMBRALES

    io = io or IOReentrenamiento()
    cliente = cliente or _cliente()
    cargar_modelo = cargar_modelo or _cargar_modelo
    desv = desv if desv is not None else desv_desde_config(h)
    nombre = nombre_modelo(h)
    chal = cliente.get_model_version(nombre, version)
    lote_eval = chal.tags["lote_evaluacion"]
    champ = cliente.get_model_version_by_alias(nombre, "champion")
    verificar_no_visto(lote_eval, cliente.get_run(champ.run_id).data.tags.get("lote_max_ventana") or None)

    ev = io.leer_lote_evaluacion(h, lote_eval)
    y = ev["y"].to_numpy(dtype=int)
    al_regla = (ev["decision_regla"] == "alertar").to_numpy()
    resultado = {"lote_id": lote_eval, "h": h, "umbral": UMBRALES[h],
                 "regla": {"alertas": int(al_regla.sum()), "fn": int(((y == 1) & ~al_regla).sum()),
                           "tasa_fn": float(((y == 1) & ~al_regla).sum() / y.sum()) if y.sum() else float("nan")},
                 "nada": {"alertas": 0, "fn": int(y.sum()), "tasa_fn": 1.0 if y.sum() else float("nan")}}
    for rol, v in (("champion", champ.version), ("challenger", version)):
        modelo = cargar_modelo(nombre, v)                 # uno a la vez (memoria)
        score = modelo.predict_proba(ev[COLUMNAS_X])[:, 1]
        del modelo
        gc.collect()
        resultado[rol] = {"version": str(v), **metricas_evaluacion(y, score, UMBRALES[h], int(al_regla.sum()))}
    promover_rec, texto = regla_promocion(resultado["champion"], resultado["challenger"], desv)
    resultado.update(desv_cv_negocio=desv, recomendacion="promover" if promover_rec else "rechazar",
                     explicacion=texto)
    io.registrar_reentrenamiento(fila_reentrenamiento(
        h, "pendiente", lote_id=chal.tags.get("lote_disparo", ""), version_challenger=version,
        version_champion_previa=champ.version, motivo_disparo=chal.tags.get("motivo", ""),
        metricas=resultado, motivo_decision=f"recomendación: {texto}"))
    return resultado


def _pendiente(io, h: int, version: str) -> dict:
    r = io.leer_reentrenamientos(h)
    if r is None or r.empty:
        return {}
    r = r[(r["decision"] == "pendiente") & (r["version_challenger"].astype(str) == str(version))]
    return r.iloc[-1].to_dict() if len(r) else {}


def promover(h: int, version: str, *, decidido_por: str = "", motivo: str = "", cliente=None, io=None) -> str:
    """Mueve `champion` a `version` (decisión humana). Guarda la versión previa en el tag
    `champion_previo` para el rollback. Devuelve la versión previa."""
    cliente = cliente or _cliente()
    io = io or IOReentrenamiento()
    nombre = nombre_modelo(h)
    previa = str(cliente.get_model_version_by_alias(nombre, "champion").version)
    pend = _pendiente(io, h, version)
    if not pend or json.loads(pend["metricas"]).get("recomendacion") != "promover":
        raise ValueError("Se requiere una evaluación favorable para promover el challenger")
    if str(pend["version_champion_previa"]) != previa:
        raise ValueError("El champion cambió después de la evaluación; compara de nuevo")
    if not motivo.strip() or not decidido_por.strip():
        raise ValueError("La aprobación requiere responsable y motivo")
    cliente.set_registered_model_alias(nombre, "champion", version)
    cliente.set_model_version_tag(nombre, version, "champion_previo", previa)
    cliente.set_model_version_tag(nombre, version, "decision", "promovido")
    io.registrar_reentrenamiento(fila_reentrenamiento(
        h, "promovido", lote_id=pend.get("lote_id"), version_challenger=version, version_champion_previa=previa,
        motivo_disparo=pend.get("motivo_disparo", ""), metricas=pend.get("metricas", ""),
        decidido_por=decidido_por, motivo_decision=motivo))
    return previa


def rechazar(h: int, version: str, motivo: str, *, decidido_por: str = "", cliente=None, io=None) -> None:
    """Deja `champion` como está; anota la decisión en la versión y en REENTRENAMIENTOS."""
    cliente = cliente or _cliente()
    io = io or IOReentrenamiento()
    nombre = nombre_modelo(h)
    previa = str(cliente.get_model_version_by_alias(nombre, "champion").version)
    cliente.set_model_version_tag(nombre, version, "decision", "rechazado")
    cliente.set_model_version_tag(nombre, version, "motivo_rechazo", motivo)
    pend = _pendiente(io, h, version)
    io.registrar_reentrenamiento(fila_reentrenamiento(
        h, "rechazado", lote_id=pend.get("lote_id"), version_challenger=version, version_champion_previa=previa,
        motivo_disparo=pend.get("motivo_disparo", ""), metricas=pend.get("metricas", ""),
        decidido_por=decidido_por, motivo_decision=motivo))


# ---------------------------------------------------------------------------
# CLI (la usa kestra/reentrenamiento.yml)
# ---------------------------------------------------------------------------
def _salida(**vars_) -> None:
    print("::" + json.dumps({"outputs": vars_}, ensure_ascii=False, default=str) + "::")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("entrenar")
    e.add_argument("--h", type=int, required=True, choices=[3, 7])
    e.add_argument("--motivo", required=True)
    e.add_argument("--lote", default="", help="lote que disparó (monitoreo)")
    e.add_argument("--salida", default="version_challenger.txt")
    v = sub.add_parser("evaluar")
    v.add_argument("--h", type=int, required=True, choices=[3, 7])
    v.add_argument("--version", required=True)
    for nombre in ("promover", "rechazar"):
        d = sub.add_parser(nombre)
        d.add_argument("--h", type=int, required=True, choices=[3, 7])
        d.add_argument("--version", required=True)
        d.add_argument("--motivo", default="")
        d.add_argument("--por", default="")
    f = sub.add_parser("fallido")
    f.add_argument("--h", type=int, required=True, choices=[3, 7])
    f.add_argument("--motivo", default="")
    f.add_argument("--lote", default="")
    a = ap.parse_args(argv)

    if a.cmd == "entrenar":
        import yaml
        cfg = yaml.safe_load((RAIZ / "monitoreo" / "config_alertas.yml").read_text(encoding="utf-8"))
        r = cfg.get("reentrenamiento", {})
        version = reentrenar(a.h, a.motivo, lote_disparo=a.lote, peso_recientes=float(r.get("peso_recientes", 3.0)),
                             n_recientes=int(r.get("n_recientes", 8)))
        Path(a.salida).write_text(version, encoding="utf-8")
        print(f"challenger {nombre_modelo(a.h)} v{version} (motivo: {a.motivo})")
        _salida(version=version)
    elif a.cmd == "evaluar":
        from src.experimento import configurar_mlflow
        configurar_mlflow()
        r = evaluar(a.h, a.version)
        print(json.dumps(r, ensure_ascii=False, indent=1, default=str))
        _salida(version=a.version, lote_id=r["lote_id"], recomendacion=r["recomendacion"],
                explicacion=r["explicacion"],
                tasa_fn_champion=r["champion"]["tasa_fn"], tasa_fn_challenger=r["challenger"]["tasa_fn"],
                pr_auc_champion=r["champion"]["pr_auc"], pr_auc_challenger=r["challenger"]["pr_auc"])
    elif a.cmd == "promover":
        previa = promover(a.h, a.version, decidido_por=a.por, motivo=a.motivo)
        print(f"PROMOVIDO {nombre_modelo(a.h)} v{a.version} (champion previo v{previa}; rollback: mover el alias)")
    elif a.cmd == "rechazar":
        rechazar(a.h, a.version, a.motivo, decidido_por=a.por)
        print(f"RECHAZADO {nombre_modelo(a.h)} v{a.version}: {a.motivo}")
    else:
        from src.simulacion import _conectar
        registrar_reentrenamiento_sf(_conectar, fila_reentrenamiento(a.h, "fallido", lote_id=a.lote,
                                                                     motivo_decision=a.motivo))
        print(f"reentrenamiento t+{a.h} marcado como fallido: {a.motivo}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
