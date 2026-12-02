"""Exporta la evidencia de la simulación de producción a CSV en docs/ (columnas en minúsculas).

    python scripts/exportar_evidencia.py            # Snowflake (ECU911.PRODUCCION) + MLflow
    python scripts/exportar_evidencia.py --solo-mlflow

Archivos (docs/):
- `monitoreo.csv`, `alertas.csv`, `reentrenamientos.csv`: copia completa de las tablas MONITOREO,
  ALERTAS y REENTRENAMIENTOS con sus mismas columnas en minúsculas. Son el respaldo CSV del tablero
  (`tablero/datos.py` los lee si Snowflake no responde). `reentrenamientos.csv` trae todas las filas
  del ciclo de cada reentrenamiento (disparado -> pendiente -> promovido/rechazado) con métricas,
  motivo del disparo y motivo de la decisión.
- `predicciones.csv`: RESUMEN por lote y horizonte, no las filas individuales. PREDICCIONES tiene una
  fila por predicción (109,760 con las entradas en JSON, decenas de MB), demasiado para el repositorio;
  el resumen trae predicciones, alertas, tasa de alertas, probabilidad media/p50/p90, respaldo,
  versiones y run_id del modelo, latencia p50/p95 (ms) y primer/último registro.
- `corridas.csv`: todas las corridas del experimento MLflow (`mlflow.search_runs`), mismas columnas
  que exportaba el notebook 06 del PSet 3 más los tags de reentrenamiento.
- `corridas_reentrenamiento.csv`: solo las corridas con `tags.fase == 'reentrenamiento'`, con la
  versión del Model Registry que generó cada una y la decisión anotada en esa versión.

Credenciales: se leen de .env (Snowflake vía src.simulacion, MLflow vía src.experimento); nunca se
imprimen ni se escriben en los CSV.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

DOCS = RAIZ / "docs"
ESQUEMA = "ECU911.PRODUCCION"
TABLAS = {"monitoreo": "MONITOREO", "alertas": "ALERTAS", "reentrenamientos": "REENTRENAMIENTOS"}
COLS_CORRIDAS = ["run_id", "tags.mlflow.runName", "tags.fase", "tags.familia", "tags.horizonte",
                 "tags.git_commit", "tags.mlflow.parentRunId", "status", "start_time", "end_time"]
TAGS_REENTRENAMIENTO = ["tags.motivo", "tags.lote_disparo", "tags.lote_evaluacion", "tags.lote_max_ventana",
                        "tags.lotes_ventana", "tags.rol", "tags.version_champion_base", "tags.run_tuning"]
SQL_PREDICCIONES = (f"SELECT LOTE_ID, HORIZONTE, TS, PROBABILIDAD, DECISION, RESPALDO, VERSION_MODELO, RUN_ID, "
                    f"LATENCIA_MS FROM {ESQUEMA}.PREDICCIONES")


# ---------------------------------------------------------------------------
# Lógica pura (con pruebas)
# ---------------------------------------------------------------------------
def minusculas(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).lower() for c in df.columns]
    return df


def _unicos(s: pd.Series) -> str:
    return ",".join(sorted(s.dropna().astype(str).unique()))


def resumen_predicciones(pred: pd.DataFrame) -> pd.DataFrame:
    """Una fila por (lote_id, h) a partir de las filas de PREDICCIONES (sin las entradas)."""
    p = minusculas(pred).rename(columns={"horizonte": "h"})
    p["alerta"] = (p["decision"] == "alertar").astype(int)
    p["respaldo"] = p["respaldo"].astype(bool).astype(int)
    p["ts"] = pd.to_datetime(p["ts"], utc=True)
    g = p.groupby(["lote_id", "h"])
    out = pd.DataFrame({
        "predicciones": g.size(),
        "alertas": g["alerta"].sum(),
        "tasa_alertas": g["alerta"].mean(),
        "prob_media": g["probabilidad"].mean(),
        "prob_p50": g["probabilidad"].median(),
        "prob_p90": g["probabilidad"].quantile(0.9),
        "respaldo": g["respaldo"].sum(),
        "versiones": g["version_modelo"].apply(_unicos),
        "run_ids": g["run_id"].apply(_unicos),
        "latencia_ms_p50": g["latencia_ms"].median(),
        "latencia_ms_p95": g["latencia_ms"].quantile(0.95),
        "ts_min": g["ts"].min(),
        "ts_max": g["ts"].max(),
    }).reset_index()
    return out.sort_values(["h", "lote_id"]).reset_index(drop=True)


def seleccionar_corridas(corridas: pd.DataFrame) -> pd.DataFrame:
    """Columnas del notebook 06 + tags de reentrenamiento + métricas y parámetros (orden alfabético),
    ordenadas por inicio. Deja fuera tags con datos del equipo local (usuario, rutas)."""
    cols = (COLS_CORRIDAS + TAGS_REENTRENAMIENTO
            + sorted(c for c in corridas.columns if c.startswith("metrics."))
            + sorted(c for c in corridas.columns if c.startswith("params.")))
    return corridas[[c for c in cols if c in corridas.columns]].sort_values("start_time").reset_index(drop=True)


def corridas_reentrenamiento(corridas: pd.DataFrame, versiones: pd.DataFrame) -> pd.DataFrame:
    """Corridas con fase == reentrenamiento, columnas vacías fuera, más la versión registrada
    (`versiones`: run_id, modelo, version, decision)."""
    r = corridas[corridas["tags.fase"] == "reentrenamiento"]
    r = r.loc[:, r.notna().any()]
    return r.merge(versiones, on="run_id", how="left").reset_index(drop=True)


# ---------------------------------------------------------------------------
# E/S
# ---------------------------------------------------------------------------
def _guardar(df: pd.DataFrame, nombre: str) -> None:
    ruta = DOCS / nombre
    df.to_csv(ruta, index=False)
    print(f"{nombre}: {len(df)} filas, {ruta.stat().st_size / 1024:.0f} KB")


def exportar_snowflake() -> None:
    from src.simulacion import IOSnowflake
    io = IOSnowflake()
    for nombre, tabla in TABLAS.items():
        df = io.consultar(f"SELECT * FROM {ESQUEMA}.{tabla} ORDER BY TS")
        _guardar(minusculas(df), f"{nombre}.csv")
    _guardar(resumen_predicciones(io.consultar(SQL_PREDICCIONES)), "predicciones.csv")


def exportar_mlflow() -> None:
    import mlflow
    from mlflow import MlflowClient

    from src.experimento import configurar_mlflow
    experimento_id = configurar_mlflow()
    corridas = mlflow.search_runs(experiment_ids=[experimento_id], max_results=50_000)
    _guardar(seleccionar_corridas(corridas), "corridas.csv")
    cliente = MlflowClient()
    versiones = pd.DataFrame([
        {"run_id": mv.run_id, "modelo": mv.name, "version": mv.version, "decision": mv.tags.get("decision", "")}
        for h in (3, 7) for mv in cliente.search_model_versions(f"name='ecu911-t{h}-modelo'")])
    _guardar(corridas_reentrenamiento(seleccionar_corridas(corridas), versiones), "corridas_reentrenamiento.csv")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--solo-mlflow", action="store_true", help="no consulta Snowflake")
    a = ap.parse_args(argv)
    if not a.solo_mlflow:
        exportar_snowflake()
    exportar_mlflow()
    return 0


if __name__ == "__main__":
    sys.exit(main())
