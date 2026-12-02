import pandas as pd
import pytest

from tablero import datos


def _mon():
    filas = []
    for lote in ("L2", "L1"):  # desordenado a propósito
        filas += [(lote, 3, "sistema", "latencia_p50_ms", "", 10.0), (lote, 3, "sistema", "latencia_p95_ms", "", 50.0),
                  (lote, 3, "datos", "psi", "n_total", 0.05), (lote, 3, "datos", "psi", "mes_obj", 0.4),
                  (lote, 3, "datos", "faltantes_pct", "n_total", 1.0),
                  (lote, 3, "desempeno", "pr_auc", "", 0.2),
                  (lote, 3, "desempeno", "fn_modelo", "", 4), (lote, 3, "desempeno", "alertas_modelo", "", 30),
                  (lote, 3, "desempeno", "fn_regla", "", 6), (lote, 3, "desempeno", "alertas_regla", "", 50),
                  (lote, 3, "desempeno", "fn_nada", "", 20), (lote, 3, "desempeno", "alertas_nada", "", 0),
                  (lote, 7, "sistema", "latencia_p50_ms", "", 99.0)]
    df = pd.DataFrame(filas, columns=["lote_id", "h", "tipo", "metrica", "feature", "valor"])
    df["ts"] = "2026-01-01"
    return datos.normalizar(df, "monitoreo")


def test_normalizar_minusculas_y_columnas_faltantes():
    df = datos.normalizar(pd.DataFrame({"LOTE_ID": ["a"], "H": ["3"], "VALOR": ["1.5"]}), "monitoreo")
    assert list(df.columns) == datos.COLS["monitoreo"]
    assert df["h"].iloc[0] == 3 and df["valor"].iloc[0] == 1.5 and df["feature"].iloc[0] == ""


def test_normalizar_disparada_texto():
    a = datos.normalizar(pd.DataFrame({"disparada": ["True", "false", "1", None]}), "alertas")
    assert a["disparada"].tolist() == [True, False, True, False]


def test_ancho_pivot_ordenado_y_horizonte():
    w = datos.ancho(_mon(), 3, "sistema", ["latencia_p50_ms", "latencia_p95_ms"])
    assert list(w.index) == ["L1", "L2"] and list(w.columns) == ["latencia_p50_ms", "latencia_p95_ms"]
    assert (w["latencia_p50_ms"] == 10.0).all()  # el h=7 no se mezcla


def test_psi_matriz_lote_por_feature():
    m = datos.psi_matriz(_mon(), 3)
    assert m.shape == (2, 2) and m.loc["L1", "mes_obj"] == 0.4
    assert datos.psi_matriz(_mon(), 7).empty


def test_desempeno_largo_incluye_alertas_de_cada_estrategia():
    d = datos.desempeno_largo(_mon(), 3)
    assert len(d) == 6
    r = d[(d.lote_id == "L1") & (d.estrategia == "No hacer nada")].iloc[0]
    assert r["fn"] == 20 and r["alertas"] == 0


def test_marcas_alertas_solo_disparadas_y_severidad_max():
    a = datos.normalizar(pd.DataFrame({
        "metrica": ["psi", "pr_auc", "psi", "latencia"], "severidad": ["media", "alta", "alta", "alta"],
        "lote_id": ["L1", "L1", "L2", "L3"], "h": [3, 3, 3, 3], "disparada": [True, True, False, True]}), "alertas")
    m = datos.marcas_alertas(a, 3).set_index("lote_id")
    assert list(m.index) == ["L1", "L3"] and m.loc["L1", "n_alertas"] == 2
    assert m.loc["L1", "severidad_max"] == "alta" and m.loc["L1", "metricas"] == "pr_auc, psi"
    assert datos.marcas_alertas(a, 7).empty


def test_marcas_reentrenamientos():
    r = datos.normalizar(pd.DataFrame({"lote_id": ["L2", None], "h": [3, 3], "decision": ["disparado", "promovido"],
                                       "version_challenger": ["2", "2"], "motivo_disparo": ["x", "y"]}), "reentrenamientos")
    m = datos.marcas_reentrenamientos(r, 3)
    assert m["lote_id"].tolist() == ["L2"] and m["decision"].iloc[0] == "disparado"


def test_marcas_reentrenamientos_una_marca_por_evento_con_decision_final():
    """El ciclo deja 3 filas por evento (disparado, pendiente, rechazado): una sola marca con la decisión final."""
    r = datos.normalizar(pd.DataFrame({
        "lote_id": ["L08", "L08", "L08", "L08", "L16"], "h": [3, 3, 3, 7, 3],
        "decision": ["disparado", "pendiente", "rechazado", "disparado", "disparado"],
        "version_challenger": ["", "3", "3", "", ""], "motivo_disparo": ["cal"] * 5,
        "ts": ["2026-12-02 03:10", "2026-12-02 03:11", "2026-12-02 03:13", "2026-12-02 03:10", "2026-12-02 03:35"]}),
        "reentrenamientos")
    m = datos.marcas_reentrenamientos(r, 3)
    assert m["lote_id"].tolist() == ["L08", "L16"]
    assert m["decision"].tolist() == ["rechazado", "disparado"]
    assert m["version_challenger"].tolist() == ["3", ""]


def test_banda_cv_claves_int_y_str():
    for clave in (3, "3"):
        cfg = {"concepto": {"k_desviaciones": 2, "cv": {clave: {"media": 0.2, "desv": 0.05}}}}
        media, piso, techo = datos.banda_cv(cfg, 3)
        assert (media, round(piso, 2), round(techo, 2)) == (0.2, 0.1, 0.3)


def _escribir_csv(d):
    for n, cols in datos.COLS.items():
        pd.DataFrame(columns=cols).to_csv(d / f"{n}.csv", index=False)


def test_cargar_cae_a_csv_si_snowflake_falla(tmp_path):
    _escribir_csv(tmp_path)

    def sin_conexion():
        raise KeyError("SNOWFLAKE_ACCOUNT")

    d, fuente = datos.cargar(tmp_path, conexion=sin_conexion)
    assert fuente.startswith("CSV") and "KeyError" in fuente and set(d) == set(datos.TABLAS)


def test_cargar_usa_snowflake_si_responde(tmp_path):
    class Cur:
        def execute(self, sql):
            self.t = sql.split(".")[-1]

        def fetch_pandas_all(self):
            return pd.DataFrame({c.upper(): [] for c in datos.COLS[self.t.lower()]})

    class Con:
        def cursor(self):
            return Cur()

        def close(self):
            pass

    d, fuente = datos.cargar(tmp_path, conexion=Con)
    assert fuente == "Snowflake" and d["alertas"].columns.tolist() == datos.COLS["alertas"]


def test_cargar_sin_snowflake_ni_csv_falla_claro(tmp_path):
    with pytest.raises(RuntimeError, match="Sin Snowflake"):
        datos.cargar(tmp_path, conexion=lambda: (_ for _ in ()).throw(OSError("x")))
