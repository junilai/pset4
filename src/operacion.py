"""
Métricas de operación por lote (monitoreo, reentrenamiento, resultado de negocio).

Decisión del modelo: alertar (preparar refuerzo para el cantón en t+3) si probabilidad >= umbral.
Costo de los errores (PSet 3): un día de alta demanda no anticipado (FN) cuesta 5 veces
una alerta innecesaria (FP).
    costo        = 5*FN + FP del modelo con su umbral de decisión
    costo_regla  = 5*FN + FP de la regla estacional (línea base de negocio)
    costo_nada   = 5*positivos (no anticipar nunca: todos los días altos son FN)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.pipeline import pr_auc, reduccion_fn_vs_regla

COSTO_FN = 5
COSTO_FP = 1

DECISION_ALERTA = "alertar"
DECISION_NORMAL = "operacion_normal"
ACCION = {
    DECISION_ALERTA: "Revisar con el jefe de turno y preparar refuerzo de operadores y unidades "
                     "para el cantón en la fecha objetivo (t+3)",
    DECISION_NORMAL: "Operación normal: sin refuerzo adicional",
}


def regla_estacional(df: pd.DataFrame) -> np.ndarray:
    """Alerta de la línea base: promedio de los 4 mismos días previos > P90 del cantón."""
    return (df["media_mismo_dia_4s"].to_numpy(dtype=float) > df["umbral_p90"].to_numpy(dtype=float))


def costo(y, alerta) -> int:
    y = np.asarray(y).astype(bool)
    alerta = np.asarray(alerta).astype(bool)
    return int(COSTO_FN * (y & ~alerta).sum() + COSTO_FP * (~y & alerta).sum())


def metricas_lote(y, score, regla, umbral: float | None = None, alerta=None) -> dict:
    """Métrica técnica y de negocio de un lote con target ya disponible.
    `alerta`: decisiones ya tomadas (p. ej. las registradas por la API); si no se da, score >= umbral."""
    y = np.asarray(y).astype(bool)
    score = np.asarray(score, dtype=float)
    regla = np.asarray(regla).astype(bool)
    alerta = (score >= umbral) if alerta is None else np.asarray(alerta).astype(bool)
    tp = int((y & alerta).sum())
    c, c_regla, c_nada = costo(y, alerta), costo(y, regla), int(COSTO_FN * y.sum())
    return {
        "filas_con_target": int(len(y)),
        "prevalencia": float(y.mean()),
        "pr_auc": pr_auc(y, score) if y.any() else float("nan"),
        "tasa_alerta": float(alerta.mean()),
        "recall": tp / max(int(y.sum()), 1),
        "precision": tp / max(int(alerta.sum()), 1),
        "fn": int((y & ~alerta).sum()),
        "fp": int((~y & alerta).sum()),
        "costo": c,
        "costo_regla": c_regla,
        "costo_nada": c_nada,
        "ahorro_vs_regla": (c_regla - c) / c_regla if c_regla else 0.0,
        "ahorro_vs_nada": (c_nada - c) / c_nada if c_nada else 0.0,
        "reduccion_fn": reduccion_fn_vs_regla(y, score, regla)["reduccion_fn"],
        "tasa_alerta_regla": float(regla.mean()),
    }
