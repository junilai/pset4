"""Exporta la evidencia de la simulación de producción a CSV en docs/ (columnas en minúsculas).

    python scripts/exportar_evidencia.py            # Snowflake (ECU911.PRODUCCION) + MLflow
    python scripts/exportar_evidencia.py --solo-mlflow
    python scripts/exportar_evidencia.py --solo-evaluacion   # solo evaluacion_resumen.csv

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
- `evaluacion_resumen.csv`: RESUMEN de EVALUACION (una fila por predicción ya etiquetada, ~105 mil) por
  lote, horizonte y grupo: `tipo` = total (grupo "todos"), region, cuartil (cuartil de volumen del
  cantón con la media diaria de emergencias del período de entrenamiento, t < 2026-03-01, igual que el
  PSet 3) o deriva (alterado / sin_alterar: los 112 cantones a los que la deriva inducida escaló el
  volumen desde L20, misma semilla que scripts/cargar_lotes.py). Trae filas, positivos, PR-AUC, alertas y FN del modelo (umbral de producción) y de la regla,
  y solo en el total los FN del modelo a igual número de alertas que la regla (spec §8b). Lo usa el
  notebook 07 (subgrupos y resultado de negocio). La región y el volumen salen de data/obt_snapshot.parquet.

Credenciales: se leen de .env (Snowflake vía src.simulacion, MLflow vía src.experimento); nunca se
imprimen ni se escriben en los CSV.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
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
SQL_EVALUACION = (f"SELECT LOTE_ID, H, COD_CANTON, PROBABILIDAD, DECISION, Y, DECISION_REGLA "
                  f"FROM {ESQUEMA}.EVALUACION")
RUTA_SNAPSHOT = RAIZ / "data" / "obt_snapshot.parquet"
CORTE_ENTRENAMIENTO = "2026-03-01"   # el champion se entrenó con t < 2026-03-01
CUARTILES = ["Q1 bajo", "Q2", "Q3", "Q4 alto"]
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


def verificar_snapshot(ruta: Path = RUTA_SNAPSHOT) -> None:
    """Falla con un mensaje claro si falta la OBT local (región y volumen del cantón para evaluacion_resumen.csv)."""
    if not Path(ruta).exists():
        raise FileNotFoundError(
            f"Falta {ruta}: el snapshot de la OBT está fuera de Git (data/ es ignorado). Créalo con "
            '`.venv/bin/python -c "from src.datos import descargar_snapshot; descargar_snapshot()"` '
            "(README, sección de datos) y vuelve a correr la exportación.")


def cuartiles_volumen(obt: pd.DataFrame, corte: str = CORTE_ENTRENAMIENTO) -> pd.Series:
    """cod_canton -> cuartil de volumen (media diaria de n_emergencias con fecha < corte), como el PSet 3."""
    vol = obt[pd.to_datetime(obt["fecha"]) < pd.Timestamp(corte)].groupby("cod_canton")["n_emergencias"].mean()
    return pd.qcut(vol.rank(method="first"), 4, labels=CUARTILES).astype(str)


def _resumen_grupo(g: pd.DataFrame, igual_alertas: bool) -> pd.Series:
    from sklearn.metrics import average_precision_score

    y = g["y"].to_numpy(dtype=int)
    score = g["probabilidad"].to_numpy(dtype=float)
    al_modelo = (g["decision"] == "alertar").to_numpy()
    al_regla = (g["decision_regla"] == "alertar").to_numpy()
    pos = int(y.sum())
    fila = {"cantones": g["cod_canton"].nunique(), "filas": len(y), "positivos": pos,
            "pr_auc": float(average_precision_score(y, score)) if pos else float("nan"),
            "alertas_modelo": int(al_modelo.sum()), "fn_modelo": int(((y == 1) & ~al_modelo).sum()),
            "alertas_regla": int(al_regla.sum()), "fn_regla": int(((y == 1) & ~al_regla).sum()),
            "fn_modelo_igual_alertas_regla": float("nan")}
    if igual_alertas:  # mismas reglas que src.reentrenar.metricas_evaluacion: las k filas de mayor score
        top = np.zeros(len(y), bool)
        top[np.argsort(-score, kind="stable")[:int(al_regla.sum())]] = True
        fila["fn_modelo_igual_alertas_regla"] = int(((y == 1) & ~top).sum())
    return pd.Series(fila)


def resumen_evaluacion(evaluacion: pd.DataFrame, cantones: pd.DataFrame) -> pd.DataFrame:
    """Una fila por (lote_id, h, tipo, grupo) a partir de las filas de EVALUACION.

    `cantones`: cod_canton + una columna por agrupación (p. ej. region, cuartil, deriva); cada una da un
    `tipo` con ese nombre, además de tipo = total (grupo "todos")."""
    ev = minusculas(evaluacion).copy()
    ev["cod_canton"] = ev["cod_canton"].astype(str)
    c = cantones.assign(cod_canton=cantones["cod_canton"].astype(str))
    tipos = [x for x in c.columns if x != "cod_canton"]
    ev = ev.merge(c, on="cod_canton", how="left")
    ev["todos"] = "todos"
    partes = []
    for tipo, col in [("total", "todos")] + [(t, t) for t in tipos]:
        r = (ev.groupby(["lote_id", "h", col])
             .apply(_resumen_grupo, igual_alertas=(tipo == "total"), include_groups=False)
             .reset_index().rename(columns={col: "grupo"}))
        partes.append(r.assign(tipo=tipo))
    out = pd.concat(partes, ignore_index=True)
    cols = ["lote_id", "h", "tipo", "grupo"]
    out = out[cols + [x for x in out.columns if x not in cols]]
    enteros = ["cantones", "filas", "positivos", "alertas_modelo", "fn_modelo", "alertas_regla", "fn_regla",
               "fn_modelo_igual_alertas_regla"]
    out[enteros] = out[enteros].astype("Int64")
    return out.sort_values(["h", "lote_id", "tipo", "grupo"]).reset_index(drop=True)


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
    exportar_evaluacion(io)


def _cantones() -> pd.DataFrame:
    obt = pd.read_parquet(RUTA_SNAPSHOT,
                          columns=["cod_canton", "fecha", "region", "n_emergencias"])
    region = obt.sort_values("fecha").groupby("cod_canton")["region"].last()
    out = pd.DataFrame({"region": region, "cuartil": cuartiles_volumen(obt)}).rename_axis("cod_canton").reset_index()
    out["deriva"] = np.where(out["cod_canton"].isin(cantones_con_deriva(out["cod_canton"])), "alterado", "sin_alterar")
    return out


def cantones_con_deriva(cantones: pd.Series) -> list[str]:
    """Los cantones que src.lotes.inducir_deriva eligió (misma semilla y fracción que cargar_lotes.py)."""
    from src.lotes import COLUMNAS_VOLUMEN, DESDE_LOTE_DERIVA, inducir_deriva
    tabla = pd.DataFrame({"cod_canton": cantones.astype(str), "lote_id": DESDE_LOTE_DERIVA})
    tabla[COLUMNAS_VOLUMEN] = 1.0
    return inducir_deriva(tabla, DESDE_LOTE_DERIVA)[1]["cantones_alterados"]


def exportar_evaluacion(io=None) -> None:
    if io is None:
        from src.simulacion import IOSnowflake
        io = IOSnowflake()
    _guardar(resumen_evaluacion(io.consultar(SQL_EVALUACION), _cantones()), "evaluacion_resumen.csv")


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
    ap.add_argument("--solo-evaluacion", action="store_true", help="solo evaluacion_resumen.csv (Snowflake)")
    a = ap.parse_args(argv)
    if not a.solo_mlflow:
        verificar_snapshot()  # antes de conectarse a Snowflake
    if a.solo_evaluacion:
        exportar_evaluacion()
        return 0
    if not a.solo_mlflow:
        exportar_snowflake()
    exportar_mlflow()
    return 0


if __name__ == "__main__":
    sys.exit(main())
