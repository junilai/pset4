"""Evaluación de alertas a partir de las métricas por lote y la configuración (config_alertas.yml).

Salida: una fila por regla evaluada con las columnas de la plantilla del enunciado
(metrica, umbral, ventana, severidad, quien_recibe, accion) + lote_id, h, feature, valor, disparada.
`disparada` es True solo si el valor SUPERA estrictamente el umbral (o cae por debajo, en PR-AUC).
Las alertas de deriva de datos nunca piden reentrenar: eso depende del desempeño (Task 12).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

RUTA_CONFIG = Path(__file__).with_name("config_alertas.yml")
COLUMNAS_ALERTAS = ["metrica", "umbral", "ventana", "severidad", "quien_recibe", "accion",
                    "lote_id", "h", "feature", "valor", "disparada"]

ACCION_DATOS = "Revisar la fuente de datos y el pipeline de features; investigar la causa del cambio"
ACCION_MODELO_DATOS = "Investigar el cambio en la distribución de probabilidades; revisar la fuente de datos"
ACCION_CONCEPTO_MEDIA = "Vigilar el siguiente lote y revisar el desempeño por cantón"
ACCION_CONCEPTO_ALTA = "Evaluar reentrenamiento del modelo (lo decide el disparador de reentrenamiento)"
ACCION_5XX = "Revisar los logs de la API y el estado del modelo; activar el respaldo por regla si persiste"
ACCION_LATENCIA = "Revisar carga, memoria del contenedor y tiempo de carga del modelo"
ACCION_CALIDAD = "Revisar la fuente de datos: nulos o valores fuera de rango antes de confiar en las predicciones"
ACCION_CATEGORIAS = "Investigar categorías nuevas en la fuente; actualizar api/categorias.json solo tras validarlas"


def cargar_config(ruta: Path | str = RUTA_CONFIG) -> dict:
    with open(ruta, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _fila(m, umbral, ventana, severidad, quien, accion, disparada):
    return {"metrica": m["metrica"], "umbral": float(umbral), "ventana": ventana, "severidad": severidad,
            "quien_recibe": quien, "accion": accion, "lote_id": m["lote_id"], "h": int(m["h"]),
            "feature": m["feature"], "valor": float(m["valor"]), "disparada": bool(disparada)}


def _regla_psi(m, cfg):
    p = cfg["psi"]
    if m["feature"] in p.get("excluir_alerta", []):  # calendario: solo informativa
        return _fila(m, p["alta"], "lote", "informativa", cfg["destinatarios"]["datos"], ACCION_DATOS, False)
    alta, media = m["valor"] > p["alta"], m["valor"] > p["media"]
    sev = "alta" if alta else "media" if media else "ninguna"
    accion = ACCION_MODELO_DATOS if m["tipo"] == "modelo" else ACCION_DATOS
    quien = cfg["destinatarios"]["modelo" if m["tipo"] == "modelo" else "datos"]
    return _fila(m, p["alta"] if alta else p["media"], "lote", sev, quien, accion, media)


def _regla_concepto(m, cfg, historial):
    c = cfg["concepto"]["cv"][int(m["h"])]
    piso = c["media"] - cfg["concepto"]["k_desviaciones"] * c["desv"]
    cae = m["valor"] < piso
    previo = pd.DataFrame()
    if len(historial):
        previo = historial[(historial["metrica"] == "pr_auc") & (historial["tipo"] == "desempeno")
                           & (historial["h"] == m["h"]) & (historial["lote_id"] < m["lote_id"])]
    consecutiva = bool(len(previo)) and previo.sort_values("lote_id")["valor"].iloc[-1] < piso
    sev = "ninguna" if not cae else "alta" if consecutiva else "media"
    return _fila(m, piso, "lote madurado (PR-AUC vs media CV - 2 desv)", sev, cfg["destinatarios"]["modelo"],
                 ACCION_CONCEPTO_ALTA if sev == "alta" else ACCION_CONCEPTO_MEDIA, cae)


def _regla_umbral(m, maximo, ventana, severidad, quien, accion):
    disp = m["valor"] > maximo
    return _fila(m, maximo, ventana, severidad if disp else "ninguna", quien, accion, disp)


def evaluar_alertas(metricas: pd.DataFrame, historial: pd.DataFrame, config: dict) -> pd.DataFrame:
    """`metricas`: filas nuevas (lote_id, h, tipo, metrica, feature, valor). `historial`: métricas previas
    (para saber si el PR-AUC ya estaba bajo el piso en el lote anterior)."""
    cfg, dest = config, config["destinatarios"]
    filas = []
    for m in metricas.to_dict("records"):
        met, tipo = m["metrica"], m["tipo"]
        if met in ("psi", "psi_probabilidad"):
            filas.append(_regla_psi(m, cfg))
        elif met == "pr_auc" and tipo == "desempeno":
            filas.append(_regla_concepto(m, cfg, historial))
        elif met == "tasa_5xx":
            filas.append(_regla_umbral(m, cfg["sistema"]["tasa_5xx_max"], "solicitudes del lote", "alta",
                                       dest["sistema"], ACCION_5XX))
        elif met == "latencia_p95_ms":
            filas.append(_regla_umbral(m, cfg["sistema"]["latencia_p95_ms_max"], "solicitudes del lote", "media",
                                       dest["sistema"], ACCION_LATENCIA))
        elif met == "faltantes_pct":
            filas.append(_regla_umbral(m, cfg["calidad"]["faltantes_pct_max"], "lote", "media",
                                       dest["datos"], ACCION_CALIDAD))
        elif met == "fuera_rango_pct":
            filas.append(_regla_umbral(m, cfg["calidad"]["fuera_rango_pct_max"], "lote", "media",
                                       dest["datos"], ACCION_CALIDAD))
        elif met == "categorias_no_vistas":
            filas.append(_regla_umbral(m, cfg["calidad"]["categorias_no_vistas_max"], "lote", "alta",
                                       dest["datos"], ACCION_CATEGORIAS))
    out = pd.DataFrame(filas, columns=COLUMNAS_ALERTAS)
    out["ts"] = pd.Timestamp.now(tz="UTC").tz_localize(None)
    return out
