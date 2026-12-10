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


def test_cuartiles_volumen_solo_con_entrenamiento():
    obt = pd.DataFrame({
        "cod_canton": ["A", "B", "C", "D", "A", "B", "C", "D"],
        "fecha": pd.to_datetime(["2026-02-01"] * 4 + ["2026-03-05"] * 4),
        "n_emergencias": [1, 5, 10, 50, 1000, 0, 0, 0]})  # las filas de producción no cuentan
    q = e.cuartiles_volumen(obt, "2026-03-01")
    assert q.to_dict() == {"A": "Q1 bajo", "B": "Q2", "C": "Q3", "D": "Q4 alto"}


def _ev():
    # L01 h3: 6 filas en 2 regiones; L01 h7: 2 filas
    return pd.DataFrame({
        "LOTE_ID": ["L01"] * 8, "H": [3] * 6 + [7] * 2,
        "COD_CANTON": ["A", "A", "B", "B", "C", "D", "A", "C"],
        "PROBABILIDAD": [0.9, 0.1, 0.8, 0.3, 0.2, 0.05, 0.5, 0.4],
        "DECISION": ["alertar", "no_alertar", "alertar", "alertar", "no_alertar", "no_alertar", "alertar", "no_alertar"],
        "Y": [1, 0, 0, 1, 1, 0, 1, 1],
        "DECISION_REGLA": ["no_alertar", "no_alertar", "alertar", "no_alertar", "alertar", "no_alertar",
                           "no_alertar", "no_alertar"]})


def _cantones():
    return pd.DataFrame({"cod_canton": ["A", "B", "C", "D"], "region": ["Costa", "Costa", "Sierra", "Sierra"],
                         "cuartil": ["Q1 bajo", "Q2", "Q3", "Q4 alto"]})


def test_resumen_evaluacion_total_y_subgrupos():
    r = e.resumen_evaluacion(_ev(), _cantones())
    assert set(r["tipo"]) == {"total", "region", "cuartil"}
    t = r[(r.tipo == "total") & (r.h == 3)].iloc[0]
    assert t["grupo"] == "todos" and t["filas"] == 6 and t["positivos"] == 3 and t["cantones"] == 4
    assert t["alertas_modelo"] == 3 and t["fn_modelo"] == 1          # escapa C (0.2)
    assert t["alertas_regla"] == 2 and t["fn_regla"] == 2            # la regla acierta solo C
    # a igual número de alertas que la regla (2): top-2 del modelo = A(0.9, y=1), B(0.8, y=0) -> FN 2
    assert t["fn_modelo_igual_alertas_regla"] == 2
    assert 0 < t["pr_auc"] <= 1
    costa = r[(r.tipo == "region") & (r.h == 3) & (r.grupo == "Costa")].iloc[0]
    assert costa["filas"] == 4 and costa["positivos"] == 2 and costa["alertas_modelo"] == 3 and costa["fn_modelo"] == 0
    assert pd.isna(costa["fn_modelo_igual_alertas_regla"])          # solo en el total
    q4 = r[(r.tipo == "cuartil") & (r.h == 3) & (r.grupo == "Q4 alto")].iloc[0]
    assert q4["positivos"] == 0 and pd.isna(q4["pr_auc"])            # sin positivos: PR-AUC indefinido
    assert list(r.columns[:4]) == ["lote_id", "h", "tipo", "grupo"]
    assert len(r[r.h == 7]) == 1 + 2 + 2                             # total + 2 regiones + 2 cuartiles


def test_resumen_evaluacion_agrupa_por_cada_columna_de_cantones():
    c = _cantones().assign(deriva=["alterado", "sin_alterar", "alterado", "sin_alterar"])
    r = e.resumen_evaluacion(_ev(), c)
    assert set(r["tipo"]) == {"total", "region", "cuartil", "deriva"}
    alt = r[(r.tipo == "deriva") & (r.h == 3) & (r.grupo == "alterado")].iloc[0]
    assert alt["filas"] == 3 and alt["cantones"] == 2   # A, A, C


def test_cantones_con_deriva_misma_eleccion_que_la_carga():
    from src.lotes import inducir_deriva, COLUMNAS_VOLUMEN
    cods = pd.Series([f"{i:04d}" for i in range(1, 21)])
    elegidos = e.cantones_con_deriva(cods)
    tabla = pd.DataFrame({"cod_canton": cods.repeat(2).to_numpy(), "lote_id": ["L19", "L20"] * 20})
    tabla[COLUMNAS_VOLUMEN] = 1.0
    out, desc = inducir_deriva(tabla, "L20")
    assert elegidos == desc["cantones_alterados"] and len(elegidos) == 10


def test_verificar_snapshot_falla_con_mensaje_claro(tmp_path):
    import pytest
    with pytest.raises(FileNotFoundError, match="descargar_snapshot"):
        e.verificar_snapshot(tmp_path / "no_existe.parquet")
    (tmp_path / "obt.parquet").write_bytes(b"x")
    e.verificar_snapshot(tmp_path / "obt.parquet")  # existe: no falla
