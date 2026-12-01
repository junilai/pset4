"""Configuración de producción: umbrales, textos de acción y tabla P90 fija.

El P90 es el del período de entrenamiento del champion (fechas t < inicio del hold-out),
por (h, cod_canton, día de la semana de t+h). Se exporta una vez con scripts/exportar_p90.py.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.experimento import score_regla_negocio

UMBRALES: dict[int, float] = {3: 0.14057, 7: 0.15664}

ACCIONES: dict[str, str] = {
    "alertar": "Emitir alerta al responsable operativo del cantón para revisión humana y posible coordinación preventiva",
    "no_alertar": "Sin alerta: seguir la planificación habitual",
}

COLUMNAS_P90 = ["h", "cod_canton", "dia_semana", "p90"]


def decidir(prob: float, h: int) -> str:
    return "alertar" if prob >= UMBRALES[h] else "no_alertar"


def cargar_p90(ruta: Path | str) -> pd.DataFrame:
    df = pd.read_csv(ruta, dtype={"cod_canton": str})
    return df[COLUMNAS_P90]


def p90_para(df_p90: pd.DataFrame, h: int, cod_canton: str, dow_obj: int) -> float | None:
    fila = df_p90[(df_p90["h"] == h) & (df_p90["cod_canton"] == str(cod_canton))
                  & (df_p90["dia_semana"] == int(dow_obj))]
    return float(fila["p90"].iloc[0]) if len(fila) else None


def regla_respaldo(filas: pd.DataFrame, df_p90: pd.DataFrame, h: int) -> pd.DataFrame:
    """Regla de negocio cuando no hay modelo: alerta si prom_4_mismo_dia > P90.

    `filas` requiere cod_canton, dow_obj y prom_4_mismo_dia. Sin fila de P90 para el
    cantón y día: no_alertar (probabilidad 0.0). `probabilidad` es solo informativa.
    """
    tabla = df_p90[df_p90["h"] == h][["cod_canton", "dia_semana", "p90"]]
    claves = pd.DataFrame({"cod_canton": filas["cod_canton"].astype(str).to_numpy(),
                           "dia_semana": filas["dow_obj"].astype(int).to_numpy()})
    p90 = claves.merge(tabla, on=["cod_canton", "dia_semana"], how="left")["p90"].to_numpy(dtype=float)
    valor = filas["prom_4_mismo_dia"].to_numpy(dtype=float)
    score = score_regla_negocio(valor, p90)
    alerta = np.nan_to_num(score, nan=-1.0) > 0
    prob = np.where(np.isnan(score), 0.0, np.clip(score, 0.0, 1.0))
    return pd.DataFrame({
        "probabilidad": prob,
        "decision": np.where(alerta, "alertar", "no_alertar"),
        "respaldo": True,
    }, index=filas.index)
