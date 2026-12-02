"""Lógica pura de scripts/exportar_evidencia.py (sin Snowflake ni MLflow)."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import exportar_evidencia as e  # noqa: E402

from tablero import datos  # noqa: E402


def _pred():
    return pd.DataFrame({
        "LOTE_ID": ["L02", "L01", "L01", "L01"], "HORIZONTE": [3, 3, 3, 7],
        "TS": ["2026-12-02T01:00:00+00:00", "2026-12-02T00:00:00+00:00", "2026-12-02T00:05:00+00:00",
               "2026-12-02T00:00:00+00:00"],
        "PROBABILIDAD": [0.5, 0.1, 0.3, 0.2], "DECISION": ["alertar", "no_alertar", "alertar", "alertar"],
        "RESPALDO": [False, False, True, False], "VERSION_MODELO": ["1", "1", None, "1"],
        "RUN_ID": ["a", "a", None, "b"], "LATENCIA_MS": [10.0, 20.0, 30.0, 5.0]})


def test_resumen_predicciones_por_lote_y_horizonte():
    r = e.resumen_predicciones(_pred())
    assert list(zip(r["h"], r["lote_id"])) == [(3, "L01"), (3, "L02"), (7, "L01")]
    l01 = r.iloc[0]
    assert l01["predicciones"] == 2 and l01["alertas"] == 1 and l01["tasa_alertas"] == 0.5
    assert l01["respaldo"] == 1 and l01["versiones"] == "1" and l01["run_ids"] == "a"
    assert l01["prob_media"] == 0.2 and l01["latencia_ms_p50"] == 25.0
    assert str(l01["ts_min"]).startswith("2026-12-02 00:00") and str(l01["ts_max"]).startswith("2026-12-02 00:05")
    assert all(c == c.lower() for c in r.columns)


def test_corridas_columnas_sin_datos_locales_y_filtro_reentrenamiento():
    c = pd.DataFrame({
        "run_id": ["r1", "r2"], "tags.fase": ["tuning", "reentrenamiento"], "tags.mlflow.user": ["x", "x"],
        "tags.mlflow.source.name": ["/ruta", "/ruta"], "tags.motivo": [None, "calendario"],
        "metrics.pr_auc_cv_mean": [0.2, None], "metrics.filas_produccion": [None, 10.0],
        "params.seed": ["1", "1"], "start_time": pd.to_datetime(["2026-12-02", "2026-11-01"]), "status": ["F", "F"]})
    s = e.seleccionar_corridas(c)
    assert "tags.mlflow.user" not in s and "tags.mlflow.source.name" not in s
    assert list(s["run_id"]) == ["r2", "r1"]  # por inicio
    v = pd.DataFrame({"run_id": ["r2"], "modelo": ["ecu911-t3-modelo"], "version": ["6"], "decision": ["rechazado"]})
    r = e.corridas_reentrenamiento(s, v)
    assert list(r["run_id"]) == ["r2"] and r["version"].iloc[0] == "6" and r["decision"].iloc[0] == "rechazado"
    assert "metrics.pr_auc_cv_mean" not in r and "metrics.filas_produccion" in r


def test_csv_exportado_lo_lee_el_tablero(tmp_path):
    """Contrato con tablero/datos.leer_csv: mismos nombres y columnas en minúsculas."""
    tablas = {
        "monitoreo": pd.DataFrame({"LOTE_ID": ["L01"], "H": [3], "TIPO": ["datos"], "METRICA": ["psi"],
                                   "FEATURE": ["lag_1d"], "VALOR": [0.3], "TS": ["2026-12-02 00:00:00"]}),
        "alertas": pd.DataFrame({c.upper(): ["x"] for c in datos.COLS["alertas"]}).assign(
            H=[3], VALOR=[0.3], DISPARADA=[True], LOTE_ID=["L20"]),
        "reentrenamientos": pd.DataFrame({c.upper(): ["x"] for c in datos.COLS["reentrenamientos"]}).assign(
            H=[3], LOTE_ID=["L08"]),
    }
    for n, df in tablas.items():
        e.minusculas(df).to_csv(tmp_path / f"{n}.csv", index=False)
    leidos = datos.leer_csv(tmp_path)
    assert bool(leidos["alertas"]["disparada"].iloc[0])
    assert datos.marcas_alertas(leidos["alertas"], 3)["lote_id"].tolist() == ["L20"]
    assert datos.marcas_reentrenamientos(leidos["reentrenamientos"], 3)["lote_id"].tolist() == ["L08"]
    assert leidos["monitoreo"]["valor"].iloc[0] == 0.3
