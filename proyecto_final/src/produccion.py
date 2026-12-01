"""Configuración de producción: umbrales, textos de acción y tabla P90 fija.

El P90 es el del período de entrenamiento del champion (fechas t < inicio del hold-out),
por (h, cod_canton, día de la semana de t+h). Se exporta una vez con scripts/exportar_p90.py.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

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
