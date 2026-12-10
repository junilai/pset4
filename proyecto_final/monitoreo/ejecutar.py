"""Monitoreo de un lote: calcula métricas, evalúa alertas, escribe MONITOREO y ALERTAS y las loguea.

Uso (lo llama kestra/monitoreo.yml):  python -m monitoreo.ejecutar L05

Para el lote k calcula datos/modelo/sistema de k y el desempeño de todo lote que acaba de madurar
(está en EVALUACION y aún no tiene métricas de desempeño en MONITOREO). Es idempotente: reejecutar
reemplaza las filas por (lote_id, h, tipo).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from monitoreo.alertas import cargar_config, evaluar_alertas
from monitoreo.deriva import COLUMNAS_METRICAS, metricas_desempeno, metricas_lote, metricas_sistema
from src.reentrenar import (debe_reentrenar, fila_reentrenamiento, hay_reentrenamiento_abierto,
                            ultimo_lote_reentrenamiento, umbrales_disparo)

RAIZ = Path(__file__).resolve().parent
HORIZONTES = (3, 7)


def cargar_referencias() -> dict[int, pd.DataFrame]:
    return {h: pd.read_parquet(RAIZ / f"referencia_t{h}.parquet") for h in HORIZONTES}


def _lote_con_predicciones(io, lote_id: str, h: int) -> pd.DataFrame | None:
    lote = io.leer_lote(lote_id, h)
    if lote.empty:
        return None
    lote = lote.copy()
    lote["cod_canton"] = lote["cod_canton"].astype(str)
    pred = io.leer_predicciones(lote_id, h)
    if len(pred):
        pred = pred.assign(cod_canton=pred["cod_canton"].astype(str))
        lote = lote.merge(pred[["cod_canton", "fecha", "probabilidad", "decision"]],
                          on=["cod_canton", "fecha"], how="left")
    return lote.assign(lote_id=lote_id, h=h)


def monitorear_lote(lote_id: str, *, io, referencias: dict, config: dict, leer_sistema) -> dict:
    """Devuelve {"metricas": df, "alertas": df}; escribe en `io` (MONITOREO y ALERTAS)."""
    metricas, historial = [], []
    for h in HORIZONTES:
        lote = _lote_con_predicciones(io, lote_id, h)
        if lote is None:
            print(f"WARN lote {lote_id} sin filas para h={h}: se omiten sus métricas de datos")
        else:
            metricas.append(metricas_lote(lote, referencias[h]))
            sistema = leer_sistema(lote_id)
            if len(sistema):
                if "horizonte" in sistema:
                    sistema = sistema[sistema["horizonte"] == h]
                metricas.append(metricas_sistema(sistema, lote_id, h))
        previos = io.historial_pr_auc(h)
        historial.append(previos)
        nuevos = sorted(set(io.lotes_evaluados(h)) - set(io.lotes_con_desempeno(h)))
        for j in nuevos:  # lotes que maduraron con este lote: se evalúan por primera vez
            ev = io.leer_evaluacion(j, h)
            if len(ev):
                m = metricas_desempeno(ev, j, h)
                metricas.append(m)
                historial.append(m[m["metrica"] == "pr_auc"])
    todas = pd.concat([m for m in metricas if len(m)], ignore_index=True) if metricas else \
        pd.DataFrame(columns=COLUMNAS_METRICAS)
    hist = pd.concat([x for x in historial if len(x)], ignore_index=True) if any(len(x) for x in historial) \
        else pd.DataFrame(columns=COLUMNAS_METRICAS)
    alertas = evaluar_alertas(todas, hist, config)
    todas["ts"] = pd.Timestamp.now(tz="UTC").tz_localize(None)
    if len(todas):
        io.reemplazar_monitoreo(todas)
    if len(alertas):
        io.reemplazar_alertas(alertas)
    return {"metricas": todas, "alertas": alertas}


def evaluar_disparos(lote_id: str, *, io, config: dict) -> dict[int, tuple[bool, str]]:
    """Por horizonte: ¿lanzar `reentrenamiento`? (desempeño en N lotes madurados o calendario).
    No relanza si hay uno abierto (último estado `disparado`/`pendiente`); al disparar agrega la fila
    `disparado` a REENTRENAMIENTOS antes de que Kestra lance el subflow."""
    r = config["reentrenamiento"]
    out = {}
    for h in HORIZONTES:
        previos = io.leer_reentrenamientos(h)
        if hay_reentrenamiento_abierto(previos, h):
            out[h] = (False, "reentrenamiento abierto (pendiente de aprobación o en curso): no se relanza")
            continue
        piso_pr, techo_fn = umbrales_disparo(config, h)
        ok, motivo = debe_reentrenar(io.historial_disparo(h), h, n=r["n_consecutivos"], umbral=piso_pr,
                                     cada_k=r["cada_k_lotes"], umbral_fn=techo_fn,
                                     desde_lote=ultimo_lote_reentrenamiento(previos, h))
        if ok:
            io.registrar_reentrenamiento(fila_reentrenamiento(h, "disparado", lote_id=lote_id,
                                                              motivo_disparo=motivo))
        out[h] = (ok, motivo)
    return out


def _log(nivel: str, mensaje: str) -> None:
    """Línea de log con nivel para Kestra (formato `::{"logs":[...]}::`) y prefijo legible."""
    print("::" + json.dumps({"logs": [{"level": nivel, "message": mensaje}]}, ensure_ascii=False) + "::")


def loguear_alertas(alertas: pd.DataFrame) -> dict:
    """alta -> ERROR, media -> WARN. Devuelve conteos para los outputs del flow."""
    disp = alertas[alertas["disparada"]] if len(alertas) else alertas
    for a in disp.itertuples(index=False):
        feat = f" [{a.feature}]" if a.feature else ""
        _log("ERROR" if a.severidad == "alta" else "WARN",
             f"ALERTA {a.severidad.upper()} {a.lote_id} t+{a.h} {a.metrica}{feat}: valor={a.valor:.4g} "
             f"umbral={a.umbral:.4g} -> {a.accion} (para: {a.quien_recibe})")
    n_alta = int((disp["severidad"] == "alta").sum()) if len(disp) else 0
    return {"alertas_total": len(disp), "alertas_altas": n_alta}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("lote_id")
    a = ap.parse_args(argv)
    from monitoreo.io_snowflake import IOMonitoreo, leer_log_sistema
    io = IOMonitoreo()
    io.asegurar_tablas()
    r = monitorear_lote(a.lote_id, io=io, referencias=cargar_referencias(), config=cargar_config(),
                        leer_sistema=leer_log_sistema)
    conteos = loguear_alertas(r["alertas"])
    print(f"Monitoreo {a.lote_id}: {len(r['metricas'])} métricas, {conteos['alertas_total']} alertas "
          f"({conteos['alertas_altas']} altas)")
    # Disparador de reentrenamiento: kestra/monitoreo.yml lanza `reentrenamiento` (Subflow, sin esperar)
    # cuando reentrenar_{h} es true. La deriva de datos sola no dispara.
    disparos = evaluar_disparos(a.lote_id, io=io, config=cargar_config())
    vars_ = {}
    for h, (ok, motivo) in disparos.items():
        _log("WARN" if ok else "INFO", f"Reentrenamiento t+{h}: {'SE LANZA' if ok else 'no'} ({motivo})")
        vars_.update({f"reentrenar_{h}": ok, f"motivo_{h}": motivo})
    print("::" + json.dumps({"outputs": {"lote_id": a.lote_id, **conteos, **vars_}}, ensure_ascii=False) + "::")
    return 0


if __name__ == "__main__":
    sys.exit(main())
