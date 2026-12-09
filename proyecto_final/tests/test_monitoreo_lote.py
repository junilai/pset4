"""Orquestación del monitoreo de un lote con Snowflake y API simulados."""
import numpy as np
import pandas as pd

from monitoreo.alertas import cargar_config
from monitoreo.ejecutar import loguear_alertas, monitorear_lote
from src.datos import COLUMNAS_X

CONFIG = cargar_config()


def _ref(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.gamma(2.0, 10.0, n) for c in COLUMNAS_X})
    df["cod_canton"] = rng.choice(["0101", "0102"], n)
    df["region"] = rng.choice(["Sierra", "Costa"], n)
    df["probabilidad"] = rng.beta(2, 12, n)
    return df


class FakeIO:
    def __init__(self, ref, escala=1.0):
        self.ref, self.escala = ref, escala
        self.monitoreo, self.alertas = pd.DataFrame(), pd.DataFrame()
        self.evaluados = {3: ["L01"], 7: []}
        self.con_desempeno = {3: [], 7: []}

    def leer_lote(self, lote_id, h):
        d = self.ref.sample(300, random_state=1).drop(columns="probabilidad").reset_index(drop=True)
        num = [c for c in COLUMNAS_X if c not in ("cod_canton", "region")]
        d[num] = d[num] * self.escala
        d["fecha"] = pd.Timestamp("2026-06-01") + pd.to_timedelta(np.arange(len(d)), unit="D")  # clave única
        return d

    def leer_predicciones(self, lote_id, h):
        d = self.leer_lote(lote_id, h)[["cod_canton", "fecha"]]
        d["probabilidad"] = 0.2
        d["decision"] = "alertar"
        return d

    def lotes_evaluados(self, h):
        return self.evaluados[h]

    def lotes_con_desempeno(self, h):
        return self.con_desempeno[h]

    def leer_evaluacion(self, lote_id, h):
        return pd.DataFrame({"y": [1, 0, 0, 1], "probabilidad": [.1, .2, .3, .05],
                             "decision": ["no_alertar"] * 4, "decision_regla": ["alertar"] * 4})

    def historial_pr_auc(self, h):
        return pd.DataFrame(columns=["lote_id", "h", "tipo", "metrica", "feature", "valor"])

    def reemplazar_monitoreo(self, df):
        self.monitoreo = df

    def reemplazar_alertas(self, df):
        self.alertas = df


def _sistema(lote_id):
    return pd.DataFrame({"status": [200, 500], "latencia_ms": [30.0, 40.0], "n": [100, 0],
                         "horizonte": [3, 3], "lote_id": lote_id})


def test_monitorear_lote_calcula_datos_sistema_y_desempeno_de_lotes_madurados():
    ref = _ref()
    io = FakeIO(ref)
    r = monitorear_lote("L05", io=io, referencias={3: ref, 7: ref}, config=CONFIG, leer_sistema=_sistema)
    m = r["metricas"]
    assert set(m["tipo"]) == {"datos", "modelo", "sistema", "desempeno"}
    des = m[m["tipo"] == "desempeno"]
    assert set(des["lote_id"]) == {"L01"} and set(des["h"]) == {3}  # el lote que maduró, no el actual
    assert set(m[m["tipo"] == "datos"]["lote_id"]) == {"L05"}
    assert set(m[m["tipo"] == "sistema"]["h"]) == {3}  # el log solo traía h=3
    assert len(io.monitoreo) == len(m) and "ts" in io.monitoreo
    alta = r["alertas"].query("disparada and severidad == 'alta'")
    assert "tasa_5xx" in set(alta["metrica"])  # 1 de 2 solicitudes con 500


def test_lote_ya_evaluado_no_se_reevalua_y_sin_deriva_no_hay_psi_alto():
    ref = _ref()
    io = FakeIO(ref)
    io.con_desempeno[3] = ["L01"]
    r = monitorear_lote("L05", io=io, referencias={3: ref, 7: ref}, config=CONFIG, leer_sistema=lambda _: pd.DataFrame())
    assert "desempeno" not in set(r["metricas"]["tipo"]) and "sistema" not in set(r["metricas"]["tipo"])
    assert not r["alertas"].query("metrica == 'psi' and disparada").shape[0]


def test_deriva_inducida_dispara_psi_alta_y_se_loguea(capsys):
    ref = _ref()
    r = monitorear_lote("L20", io=FakeIO(ref, escala=0.6), referencias={3: ref, 7: ref}, config=CONFIG,
                        leer_sistema=lambda _: pd.DataFrame())
    assert r["alertas"].query("metrica == 'psi' and disparada and severidad == 'alta'").shape[0] > 5
    c = loguear_alertas(r["alertas"])
    assert c["alertas_altas"] > 5
    salida = capsys.readouterr().out
    assert '"level": "ERROR"' in salida and "ALERTA ALTA L20" in salida


def test_flow_monitoreo_es_valido_y_lo_llama_produccion_lotes():
    from pathlib import Path

    import yaml
    raiz = Path(__file__).resolve().parents[1]
    flow = yaml.safe_load((raiz / "kestra" / "monitoreo.yml").read_text(encoding="utf-8"))
    prod = yaml.safe_load((raiz / "kestra" / "produccion_lotes.yml").read_text(encoding="utf-8"))
    sub = next(t for t in prod["tasks"] if t["type"].endswith("Subflow"))
    assert (flow["id"], flow["namespace"]) == (sub["flowId"], sub["namespace"])
    assert flow["inputs"][0]["id"] == "lote_id" == list(sub["inputs"])[0]
    assert "monitoreo/**" in flow["tasks"][0]["namespaceFiles"]["include"]
    deploy = (raiz / "kestra" / "deploy_flows.sh").read_text(encoding="utf-8")
    assert "/monitoreo/*.py" in deploy and "config_alertas.yml" in deploy and "referencia_t*.parquet" in deploy
    assert "./monitoreo:/monitoreo:ro" in (raiz / "docker-compose.yml").read_text(encoding="utf-8")


def test_asegurar_tablas_crea_evaluacion_antes_del_primer_lote_maduro():
    """En L01 ningún lote ha madurado: `evaluar` no crea EVALUACION y el monitoreo la lee igual.
    asegurar_tablas debe crearla con el mismo DDL que src.simulacion."""
    from monitoreo.io_snowflake import IOMonitoreo
    from src.simulacion import IOSnowflake

    sentencias = []

    class Cursor:
        def execute(self, sql, params=()):
            sentencias.append(" ".join(sql.split()))

    class Con:
        def cursor(self):
            return Cursor()
        def close(self):
            pass

    IOMonitoreo(conexion=Con).asegurar_tablas()
    esperado = f"CREATE TABLE IF NOT EXISTS ECU911.PRODUCCION.EVALUACION ({IOSnowflake._ddl('EVALUACION')})"
    assert " ".join(esperado.split()) in sentencias


def test_escribir_usa_tipos_logicos_para_que_ts_no_quede_en_el_ano_56_millones(monkeypatch):
    """Sin use_logical_type, write_pandas guarda los TIMESTAMP_NTZ de pandas (ns) como si fueran
    microsegundos: el TS de MONITOREO/ALERTAS salía en el año 56920590."""
    import snowflake.connector.pandas_tools as pt

    from monitoreo.io_snowflake import IOMonitoreo

    llamadas = []
    monkeypatch.setattr(pt, "write_pandas", lambda con, df, tabla, **kw: llamadas.append((tabla, df, kw)))

    class Con:
        def close(self):
            pass

    df = pd.DataFrame({"lote_id": ["L01"], "h": [3], "tipo": ["datos"], "metrica": ["filas"], "feature": [""],
                       "valor": [1.0], "ts": [pd.Timestamp("2026-12-02 02:23:12")]})
    IOMonitoreo(conexion=Con)._escribir(df, "MONITOREO")
    tabla, enviado, kw = llamadas[0]
    assert tabla == "MONITOREO" and kw.get("use_logical_type") is True
    assert enviado["TS"].iloc[0] == pd.Timestamp("2026-12-02 02:23:12")
