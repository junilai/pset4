"""Operación de la API: modelo falso, respaldo, interruptor, alias movido y registro."""
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import crear_app
from api.modelos import GestorModelos
from api.registro import RegistroArchivo, RegistroSnowflake
from src.datos import COLUMNAS_X
from src.produccion import ACCIONES, UMBRALES, cargar_p90
from tests.test_contrato import obs_valida

RUTA_P90 = Path(__file__).resolve().parents[1] / "api" / "p90_entrenamiento.csv"

TOKEN = "secreto-test"


class ModeloFalso:
    """predict_proba devuelve siempre `p` para la clase positiva y guarda lo recibido."""

    def __init__(self, p: float):
        self.p = p
        self.recibido = None

    def predict_proba(self, X):
        self.recibido = X
        return np.column_stack([np.full(len(X), 1 - self.p), np.full(len(X), self.p)])


class FuenteFalsa:
    def __init__(self, p=0.5, version="1"):
        self.p, self.version, self.modelos = p, version, {}

    def __call__(self, h):
        m = ModeloFalso(self.p)
        self.modelos[h] = m
        return m, {"nombre": f"ecu911-t{h}-modelo", "version": self.version,
                   "alias": "champion", "run_id": f"run-{self.version}"}


class RegistroMemoria:
    def __init__(self):
        self.filas = []

    def guardar(self, filas):
        self.filas.extend(filas)


@pytest.fixture
def p90():
    return cargar_p90(RUTA_P90)


def cliente(p90, fuente=None, registro=None, respaldo=False, ttl=30, tmp=None):
    registro = registro if registro is not None else RegistroMemoria()
    fuente = fuente if fuente is not None else FuenteFalsa()
    app = crear_app(GestorModelos(fuente, ttl_s=ttl), registro, p90, respaldo,
                    token_admin=TOKEN, ruta_log_sistema=(tmp / "sistema.jsonl") if tmp else None)
    return TestClient(app), registro, fuente


def cuerpo(n=1, h=3, **cambios):
    return {"horizonte": h, "observaciones": [obs_valida(**cambios) for _ in range(n)], "lote_id": "L1"}


def test_valida_devuelve_200_con_esquema(p90):
    c, reg, _ = cliente(p90, FuenteFalsa(p=0.30))
    r = c.post("/predecir", json=cuerpo(2))
    assert r.status_code == 200
    preds = r.json()["predicciones"]
    assert len(preds) == 2
    p = preds[0]
    assert set(p) == {"id_prediccion", "probabilidad", "decision", "accion", "version_modelo",
                      "run_id", "horizonte", "umbral", "respaldo"}
    assert p["decision"] == "alertar" and p["accion"] == ACCIONES["alertar"]
    assert p["umbral"] == UMBRALES[3] and p["respaldo"] is False
    assert len(reg.filas) == 2


def test_decision_no_alertar_bajo_umbral(p90):
    c, _, _ = cliente(p90, FuenteFalsa(p=0.01))
    p = c.post("/predecir", json=cuerpo(h=7)).json()["predicciones"][0]
    assert p["decision"] == "no_alertar" and p["accion"] == ACCIONES["no_alertar"]
    assert p["umbral"] == UMBRALES[7]


def test_modelo_recibe_columnas_y_dtypes(p90):
    c, _, fuente = cliente(p90)
    c.post("/predecir", json=cuerpo(2))
    X = fuente.modelos[3].recibido
    assert list(X.columns) == list(COLUMNAS_X)
    assert str(X["dia_semana"].dtype) == "float64" and str(X["es_feriado"].dtype) == "float64"
    assert X["cod_canton"].iloc[0] == "0101" and X["region"].iloc[0] == "Sierra"


def test_campo_faltante_422(p90):
    c, reg, _ = cliente(p90)
    o = obs_valida()
    del o["lag_7d"]
    r = c.post("/predecir", json={"horizonte": 3, "observaciones": [o]})
    assert r.status_code == 422 and "lag_7d" in json.dumps(r.json())
    assert reg.filas == []


def test_tipo_incorrecto_422(p90):
    c, _, _ = cliente(p90)
    r = c.post("/predecir", json=cuerpo(n_emergencias="muchas"))
    assert r.status_code == 422 and "n_emergencias" in json.dumps(r.json())


def test_categoria_desconocida_422(p90):
    c, _, _ = cliente(p90)
    r = c.post("/predecir", json=cuerpo(cod_canton="9999"))
    assert r.status_code == 422
    assert "cod_canton" in json.dumps(r.json()["detail"][0]["loc"])


def test_lista_con_un_invalido_devuelve_422_con_indice(p90):
    c, reg, _ = cliente(p90)
    cuerpo_mixto = {"horizonte": 3, "observaciones": [obs_valida(), obs_valida(), obs_valida(mes_obj=13)]}
    r = c.post("/predecir", json=cuerpo_mixto)
    assert r.status_code == 422
    loc = r.json()["detail"][0]["loc"]
    assert 2 in loc and "mes_obj" in loc
    assert reg.filas == []


def test_sin_modelo_usa_respaldo(p90):
    c, reg, _ = cliente(p90, fuente=lambda h: (None, {}))
    fila = p90[(p90["h"] == 3) & (p90["cod_canton"] == "0101") & (p90["dia_semana"] == 6)].iloc[0]
    alto = c.post("/predecir", json=cuerpo(prom_4_mismo_dia=float(fila["p90"]) + 10)).json()["predicciones"][0]
    bajo = c.post("/predecir", json=cuerpo(prom_4_mismo_dia=0)).json()["predicciones"][0]
    assert alto["respaldo"] is True and alto["decision"] == "alertar"
    assert bajo["respaldo"] is True and bajo["decision"] == "no_alertar"
    assert alto["version_modelo"] is None and alto["id_prediccion"]
    assert all(f["respaldo"] is True for f in reg.filas)
    assert c.get("/salud").json()["modelos"] == {"3": False, "7": False}


def test_modelo_que_falla_cae_a_respaldo(p90):
    class Roto:
        def predict_proba(self, X):
            raise RuntimeError("boom")
    c, _, _ = cliente(p90, fuente=lambda h: (Roto(), {"version": "1"}))
    assert c.post("/predecir", json=cuerpo()).json()["predicciones"][0]["respaldo"] is True


def test_interruptor_activa_respaldo(p90):
    c, _, _ = cliente(p90, FuenteFalsa(p=0.9))
    assert c.post("/predecir", json=cuerpo()).json()["predicciones"][0]["respaldo"] is False
    assert c.post("/admin/respaldo", json={"activo": True}, headers={"X-Token": "malo"}).status_code == 403
    assert c.post("/admin/respaldo", json={"activo": True}).status_code == 403
    assert c.post("/admin/respaldo", json={"activo": True}, headers={"X-Token": TOKEN}).status_code == 200
    assert c.get("/salud").json()["modo_respaldo"] is True
    assert c.post("/predecir", json=cuerpo()).json()["predicciones"][0]["respaldo"] is True
    c.post("/admin/respaldo", json={"activo": False}, headers={"X-Token": TOKEN})
    assert c.post("/predecir", json=cuerpo()).json()["predicciones"][0]["respaldo"] is False


def test_alias_movido_se_refleja(p90):
    fuente = FuenteFalsa(version="1")
    c, _, _ = cliente(p90, fuente, ttl=0)
    assert c.get("/modelo").json()["3"]["version"] == "1"
    fuente.version = "2"
    assert c.get("/modelo").json()["3"]["version"] == "2"
    p = c.post("/predecir", json=cuerpo()).json()["predicciones"][0]
    assert p["version_modelo"] == "2" and p["run_id"] == "run-2"


def test_ttl_cachea_la_fuente(p90):
    llamadas = []
    def fuente(h):
        llamadas.append(h)
        return ModeloFalso(0.5), {"version": "1"}
    g = GestorModelos(fuente, ttl_s=1000)
    g.obtener(3); g.obtener(3)
    assert llamadas == [3]


def test_fuente_caida_conserva_ultimo_modelo():
    estado = {"ok": True}
    def fuente(h):
        if not estado["ok"]:
            raise ConnectionError("mlflow caído")
        return ModeloFalso(0.5), {"version": "1"}
    g = GestorModelos(fuente, ttl_s=0)
    g.obtener(3)
    estado["ok"] = False
    m, meta = g.obtener(3)
    assert m is not None and meta["version"] == "1"


def test_registro_falla_no_rompe_respuesta(p90, tmp_path):
    def conexion_rota():
        raise ConnectionError("snowflake caído")
    archivo = tmp_path / "respaldo.jsonl"
    reg = RegistroSnowflake(conexion_rota, RegistroArchivo(archivo))
    c, _, _ = cliente(p90, registro=reg)
    r = c.post("/predecir", json=cuerpo(2))
    assert r.status_code == 200
    lineas = [json.loads(x) for x in archivo.read_text(encoding="utf-8").splitlines()]
    assert len(lineas) == 2 and lineas[0]["lote_id"] == "L1"


def test_cada_prediccion_trae_version_y_id(p90):
    c, reg, _ = cliente(p90, FuenteFalsa(version="7"))
    preds = c.post("/predecir", json=cuerpo(3)).json()["predicciones"]
    assert len({p["id_prediccion"] for p in preds}) == 3
    assert all(p["version_modelo"] == "7" for p in preds)
    fila = reg.filas[0]
    assert set(fila) == {"id_prediccion", "ts", "lote_id", "horizonte", "entradas", "probabilidad",
                         "decision", "respaldo", "nombre_modelo", "version_modelo", "run_id",
                         "latencia_ms", "status"}
    assert json.loads(fila["entradas"])["cod_canton"] == "0101"


def test_solicitudes_incluidas_4xx_van_al_log_de_sistema(p90, tmp_path):
    c, _, _ = cliente(p90, tmp=tmp_path)
    c.post("/predecir", json=cuerpo())
    c.post("/predecir", json=cuerpo(cod_canton="9999"))
    filas = [json.loads(x) for x in (tmp_path / "sistema.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [f["status"] for f in filas] == [200, 422]
    assert filas[0]["n"] == 1 and filas[0]["latencia_ms"] >= 0


def test_salud_y_modelo(p90):
    c, _, _ = cliente(p90)
    s = c.get("/salud").json()
    assert s["estado"] == "ok" and s["modelos"] == {"3": True, "7": True} and s["modo_respaldo"] is False
    m = c.get("/modelo").json()
    assert set(m) == {"3", "7"} and m["7"]["alias"] == "champion"


def test_app_de_modulo_no_revienta_sin_mlflow(tmp_path, monkeypatch):
    monkeypatch.setattr("api.registro.RUTA_SISTEMA", tmp_path / "sistema.jsonl")
    from api.main import app
    c = TestClient(app)
    assert c.get("/salud").status_code == 200


def test_acepta_una_sola_observacion(p90):
    c, reg, _ = cliente(p90)
    r = c.post("/predecir", json={"horizonte": 3, "observaciones": obs_valida()})
    assert r.status_code == 200 and len(r.json()["predicciones"]) == 1 and len(reg.filas) == 1
    r = c.post("/predecir", json={"horizonte": 3, "observaciones": obs_valida(mes_obj=13)})
    assert r.status_code == 422 and "mes_obj" in r.json()["detail"][0]["loc"]


def test_snowflake_usa_sql_multifila_reescribible():
    from snowflake.connector._internal.text_utils import extract_values_clause

    from api.registro import COLUMNAS

    capturado = {}

    class Cursor:
        def execute(self, sql):
            pass

        def executemany(self, sql, filas):
            capturado["sql"], capturado["filas"] = sql, filas

    class Conexion:
        def cursor(self):
            return Cursor()

        def close(self):
            capturado["cerrada"] = True

    fila = {c: None for c in COLUMNAS}
    RegistroSnowflake(lambda: Conexion(), RegistroMemoria()).guardar([fila])
    sql = capturado["sql"]
    assert extract_values_clause(sql) is not None
    assert sql.count("%s") == len(COLUMNAS) and "PARSE_JSON(column5)" in sql
    assert len(capturado["filas"][0]) == len(COLUMNAS) and capturado["cerrada"]


def test_snowflake_crea_la_tabla_una_sola_vez_antes_de_insertar():
    from api.registro import COLUMNAS

    sentencias = []

    class Cursor:
        def execute(self, sql):
            sentencias.append(sql)

        def executemany(self, sql, filas):
            sentencias.append(sql)

    class Conexion:
        def cursor(self):
            return Cursor()

        def close(self):
            pass

    reg = RegistroSnowflake(lambda: Conexion(), RegistroMemoria())
    fila = {c: None for c in COLUMNAS}
    reg.guardar([fila])
    reg.guardar([fila])
    ddl = [s for s in sentencias if s.startswith("CREATE TABLE")]
    assert len(ddl) == 1 and sentencias[0] == ddl[0]
    assert "IF NOT EXISTS ECU911.PRODUCCION.PREDICCIONES" in ddl[0]
    for c in COLUMNAS:
        assert c.upper() in ddl[0]
    assert "ENTRADAS VARIANT" in ddl[0] and "TS TIMESTAMP_TZ" in ddl[0]
    assert sum(s.startswith("INSERT") for s in sentencias) == 2


def test_salud_no_consulta_la_fuente_tras_cargar(p90):
    llamadas = []
    def fuente(h):
        llamadas.append(h)
        return ModeloFalso(0.5), {"version": "1"}
    c, _, _ = cliente(p90, fuente=fuente, ttl=0)
    c.get("/modelo")
    n = len(llamadas)
    for _ in range(3):
        assert c.get("/salud").status_code == 200
    assert len(llamadas) == n


def test_se_sirve_cache_mientras_otro_hilo_refresca():
    import threading
    liberar, dentro = threading.Event(), threading.Event()
    estado = {"lento": False}
    def fuente(h):
        if estado["lento"]:
            dentro.set()
            liberar.wait(5)
        return ModeloFalso(0.5), {"version": "2" if estado["lento"] else "1"}
    g = GestorModelos(fuente, ttl_s=0)
    g.obtener(3)
    estado["lento"] = True
    hilo = threading.Thread(target=g.obtener, args=(3,))
    hilo.start()
    assert dentro.wait(5)
    m, meta = g.obtener(3)  # no debe bloquear ni llamar a la fuente
    assert meta["version"] == "1"
    liberar.set(); hilo.join()
    assert g.obtener(3)[1]["version"] == "2"


def test_log_de_sistema_lleva_lote_y_horizonte_tambien_en_422(p90, tmp_path):
    c, _, _ = cliente(p90, tmp=tmp_path)
    c.post("/predecir", json=cuerpo(h=7))
    c.post("/predecir", json=cuerpo(cod_canton="9999"))  # 422: el lote debe quedar registrado
    filas = [json.loads(x) for x in (tmp_path / "sistema.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(f["status"], f["lote_id"], f["horizonte"]) for f in filas] == [(200, "L1", 7), (422, "L1", 3)]


def test_endpoint_sistema_devuelve_solicitudes_del_lote(p90, tmp_path):
    c, _, _ = cliente(p90, tmp=tmp_path)
    c.post("/predecir", json=cuerpo())
    c.post("/predecir", json={**cuerpo(), "lote_id": "L2"})
    r = c.get("/sistema/L2")
    assert r.status_code == 200
    filas = r.json()
    assert len(filas) == 1 and filas[0]["lote_id"] == "L2" and filas[0]["status"] == 200
    assert c.get("/sistema/L9").json() == []
