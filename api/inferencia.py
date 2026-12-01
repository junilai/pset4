"""Comparte la decisión, trazabilidad y respaldo entre API y replay."""
from datetime import datetime, timedelta, timezone
import time
from uuid import uuid4

import numpy as np

from api.esquemas import marco
from src.politica import GOLD, HORIZONTE


def puntuar(filas, fechas, version, perfil, motivo=None, lote=None, marca=None, ids=None):
    inicio = time.perf_counter()
    x = marco(filas)
    probabilidades = [None] * len(filas)
    niveles = []
    for row in filas:
        niveles.append(perfil.get("p90", {}).get(f'{row["cod_canton"]}:{row["dow_obj"]}'))
    baseline = [None if p is None else row["prom_4_mismo_dia"] > p for row, p in zip(filas, niveles)]
    if version is not None and motivo is None:
        try:
            prob = version.modelo.predict_proba(x)[:, 1]
            if not np.isfinite(prob).all() or ((prob < 0) | (prob > 1)).any():
                raise ValueError("Probabilidades inválidas")
            probabilidades = [float(p) for p in prob]
        except Exception:
            motivo = "error_inferencia"
    elif motivo is None:
        motivo = "modelo_no_disponible"
    decisiones = ([p >= version.umbral for p in probabilidades] if motivo is None else baseline)
    meta = version.datos() if motivo is None else {}
    respaldo = perfil.get("manifest", {})
    latencia = round(1000 * (time.perf_counter() - inicio) / max(1, len(filas)), 6)
    ts = marca or datetime.now(timezone.utc).isoformat()
    return [
        {
            "id_prediccion": ids[i] if ids else uuid4().hex, "timestamp": ts, "lote": lote,
            "fecha": fecha.isoformat(), "fecha_objetivo": (fecha + timedelta(days=HORIZONTE)).isoformat(),
            "entradas": row, "probabilidad": prob, "decision": (
                "revision_manual_sin_datos" if decision is None else
                "revisar_refuerzo_preventivo" if decision else "mantener_planificacion"
            ),
            "version_modelo": meta.get("version", "regla-estacional-v1"),
            "nombre_modelo": meta.get("nombre", "regla_estacional"),
            "run_id": meta.get("run_id"), "respaldo": motivo is not None,
            "motivo_respaldo": motivo, "latencia_ms": latencia,
            "p90_referencia": nivel, "decision_baseline": base,
            "snapshot_sha256": meta.get("snapshot_sha256", respaldo.get("dataset_sha256")),
            "tabla_origen": meta.get("tabla_origen", respaldo.get("tabla_origen")),
            "corte_entrenamiento": meta.get("corte_entrenamiento", respaldo.get("train_end")),
            "tablas_gold": list(GOLD), "fuente_modelo": meta.get("fuente", "regla_estacional"),
        }
        for i, ((row, fecha), prob, decision, nivel, base) in enumerate(
            zip(zip(filas, fechas), probabilidades, decisiones, niveles, baseline)
        )
    ]
