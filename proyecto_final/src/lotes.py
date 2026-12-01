"""Lotes semanales de producción simulada, revelado del target y deriva inducida.

Decisiones:
- Un lote = una semana ISO de la fecha de ejecución `t` (`fecha`). Las semanas parciales en los
  bordes (p. ej. un solo día al inicio) se conservan como lotes propios; no se fusionan, para que
  cada lote siga siendo exactamente una semana ISO.
- El target (`n_obj`) se revela por separado: solo entran al desempeño las filas con
  `fecha_obj <= hasta`.
- El target de producción usa el P90 fijo del período de entrenamiento del champion.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.datos import COLUMNAS_X, SERVICIOS
from src.validacion import etiquetar

# Parámetros de la deriva inducida (se ajustan en el notebook de simulación).
DESDE_LOTE_DERIVA = "L20"
FACTOR_DERIVA = 0.6

# Columnas de volumen que se escalan (spec 7.7). `tendencia_7_28` es un cociente de medias y
# no se toca; calendario, ids y binarias tampoco.
COLUMNAS_VOLUMEN = (
    ["n_emergencias"] + SERVICIOS
    + ["lag_1d", "lag_7d", "lag_14d", "lag_28d", "media_prev_7d", "media_prev_28d", "prom_4_mismo_dia"]
)
assert set(COLUMNAS_VOLUMEN) <= set(COLUMNAS_X)


def asignar_lotes(tabla: pd.DataFrame) -> pd.DataFrame:
    """Añade `lote_id` ("L01"...) por semana ISO de `fecha`, en orden cronológico.
    Funciona también con tablas de varios horizontes (mismo id para la misma semana)."""
    iso = tabla["fecha"].dt.isocalendar()
    clave = iso["year"].astype(int) * 100 + iso["week"].astype(int)
    orden = {k: i + 1 for i, k in enumerate(sorted(clave.unique()))}
    out = tabla.copy()
    out["lote_id"] = clave.map(orden).map(lambda i: f"L{i:02d}")
    return out.sort_values(["lote_id", "cod_canton", "fecha"]).reset_index(drop=True)


def revelar_targets(tabla: pd.DataFrame, hasta: pd.Timestamp) -> pd.DataFrame:
    """Solo las filas cuyo target ya ocurrió (`fecha_obj <= hasta`)."""
    return tabla[tabla["fecha_obj"] <= pd.Timestamp(hasta)].copy()


def etiquetar_produccion(tabla: pd.DataFrame, df_p90: pd.DataFrame, h: int) -> np.ndarray:
    """y = 1 si `n_obj` supera el P90 fijo de entrenamiento (cantón, día de la semana de t+h)."""
    p90 = (df_p90[df_p90["h"] == h]
           .assign(cod_canton=lambda d: d["cod_canton"].astype(str))
           .set_index(["cod_canton", "dia_semana"])["p90"])
    return etiquetar(tabla, p90)


def inducir_deriva(tabla: pd.DataFrame, desde_lote: str, factor: float = FACTOR_DERIVA,
                   frac_cantones: float = 0.5, seed: int = 42) -> tuple[pd.DataFrame, dict]:
    """Simula un cambio permanente del sistema de reporte: multiplica por `factor` las columnas de
    volumen de la fracción de cantones elegida (semilla fija) desde `desde_lote` hasta el final.
    No toca `n_obj`. Devuelve (tabla con columna `alterado`, descripción exacta)."""
    cantones = np.array(sorted(tabla["cod_canton"].astype(str).unique()))
    n = int(round(len(cantones) * frac_cantones))
    elegidos = sorted(np.random.default_rng(seed).choice(cantones, size=n, replace=False).tolist())
    mascara = (tabla["cod_canton"].astype(str).isin(elegidos) & (tabla["lote_id"] >= desde_lote)).to_numpy()
    out = tabla.copy()
    for c in COLUMNAS_VOLUMEN:
        out[c] = out[c].astype(float)
        out.loc[mascara, c] = out.loc[mascara, c] * factor
    out["alterado"] = mascara
    desc = {
        "desde_lote": desde_lote,
        "lotes_alterados": sorted(out.loc[mascara, "lote_id"].unique().tolist()),
        "factor": factor,
        "frac_cantones": frac_cantones,
        "seed": seed,
        "cantones_alterados": elegidos,
        "columnas": list(COLUMNAS_VOLUMEN),
        "filas_alteradas": int(mascara.sum()),
        "no_alterado": ["n_obj", "fecha", "fecha_obj", "ids", "calendario", "binarias", "tendencia_7_28"],
    }
    return out, desc
