"""Indicadores operativos para predicciones con etiquetas disponibles."""
from collections import defaultdict
from datetime import date
from math import isfinite

import numpy as np
from sklearn.metrics import average_precision_score

ALERTA = "revisar_refuerzo_preventivo"


def comparar_cupo_semanal(filas):
    """Asigna el cupo de la regla por semana ISO y desempata por fecha y cantón.

    El orden usa solamente entradas y probabilidades. Las etiquetas se consultan
    después de escoger los avisos. Se debe pasar la serie completa para que una
    semana partida entre dos lotes se agrupe en un solo cupo.
    """
    grupos = defaultdict(list)
    for fila in filas:
        iso = date.fromisoformat(fila["fecha"]).isocalendar()
        grupos[iso.year, iso.week].append(fila)

    resumen = []
    for (anio, semana), grupo in sorted(grupos.items()):
        regla = [f for f in grupo if f["decision_baseline"] is True]
        k = len(regla)
        positivas = sum(f["target"] for f in grupo)
        elegibles = [f for f in grupo if f["probabilidad"] is not None
                     and isfinite(f["probabilidad"]) and not f.get("respaldo")]
        comparable = (len(elegibles) == len(grupo)
                      and all(f["decision_baseline"] is not None for f in grupo))
        ordenadas = sorted(elegibles, key=lambda f: (-f["probabilidad"], f["fecha"], f["entradas"]["cod_canton"]))
        seleccion = ordenadas[:k]
        avisos = [f for f in grupo if f["decision"] == ALERTA]
        resumen.append({
            "semana": f"{anio}-W{semana:02}", "desde": min(f["fecha"] for f in grupo),
            "hasta": max(f["fecha"] for f in grupo), "filas": len(grupo), "positivos": positivas,
            "alertas_modelo": len(avisos), "alertas_regla": k,
            "fn_modelo": positivas - sum(f["target"] for f in avisos),
            "fn_regla": positivas - sum(f["target"] for f in regla),
            "fn_modelo_cupo": positivas - sum(f["target"] for f in seleccion) if comparable else None,
            "comparable": comparable,
        })
    return resumen


def resumen(filas):
    if not filas:
        return {"evaluadas": 0, "positivos": 0, "pr_auc": None, "reduccion_fn": None}
    y = np.array([r["target"] for r in filas], dtype=bool)
    alerta = np.array([r["decision"] == ALERTA for r in filas])
    regla = np.array([bool(r["decision_baseline"]) for r in filas])
    fn, fn_regla = int(np.sum(y & ~alerta)), int(np.sum(y & ~regla))
    scores = [r["probabilidad"] for r in filas]
    ap = float(average_precision_score(y, scores)) if y.any() and all(x is not None for x in scores) else None
    prevalencia = float(y.mean())
    comparadas = comparar_cupo_semanal(filas)
    fn_cupo = (sum(s["fn_modelo_cupo"] for s in comparadas)
               if all(s["comparable"] for s in comparadas) else None)
    return {"evaluadas": len(filas), "positivos": int(y.sum()), "pr_auc": ap,
            "prevalencia": prevalencia, "pr_auc_sobre_prevalencia": ap / prevalencia if ap is not None else None,
            "fn_modelo": fn, "fn_baseline": fn_regla, "fn_no_actuar": int(y.sum()),
            "fp_modelo": int(np.sum(~y & alerta)), "fp_baseline": int(np.sum(~y & regla)),
            "alertas_modelo": int(alerta.sum()), "cupo_alertas": int(regla.sum()),
            "fn_modelo_cupo": fn_cupo,
            "reduccion_fn_cupo": 1 - fn_cupo / fn_regla if fn_cupo is not None and fn_regla else None,
            "tasa_alerta": float(alerta.mean()), "tasa_alerta_baseline": float(regla.mean()),
            "precision": float(y[alerta].mean()) if alerta.any() else None,
            "reduccion_fn": 1 - fn / fn_regla if fn_regla else None}
