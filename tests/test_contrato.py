import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import crear_api
from api.registro import Version
from api.seguridad import Accesos
from src.almacen import Almacen

ORIGIN = "http://127.0.0.1:8000"
FIXTURE = Path(__file__).parent / "fixtures"


class Fijo:
    def __init__(self, version=None):
        self.version = version

    def actual(self, renovar=False):
        return self.version


@pytest.fixture(scope="module")
def modelo_fixture():
    import mlflow.sklearn
    return mlflow.sklearn.load_model(str(FIXTURE / "modelo"))


@pytest.fixture(scope="module")
def entrada():
    import pandas as pd
    registros = pd.read_csv(FIXTURE / "muestra.csv", dtype={"cod_canton": str})
    return registros.drop(columns="target").iloc[0].to_dict()


@pytest.fixture
def cliente(tmp_path, modelo_fixture, entrada):
    auth = Accesos(tmp_path / "auth.sqlite")
    auth.alta("operador", "clave-de-test-tampoco-real", "operador")
    auth.alta("lector", "clave-de-test-tampoco-real", "lector")
    meta = json.loads((FIXTURE / "metrica.json").read_text())
    reg = Fijo(Version(modelo_fixture, "1", meta["run_id"], .14057,
                       meta["dataset_sha256"], "OBT_LOCAL_CSV", meta["train_end"], "fixture"))
    db = Almacen(tmp_path / "ops.sqlite")
    perfil = {"p90": {f"{entrada['cod_canton']}:{entrada['dow_obj']}": 0.}}
    with TestClient(crear_api(registro=reg, accesos=auth, almacen=db, perfil=perfil), base_url=ORIGIN) as client:
        yield client, reg, db


def login(client, nombre="operador"):
    r = client.post("/sesion", json={"usuario": nombre, "clave": "clave-de-test-tampoco-real"},
                    headers={"Origin": ORIGIN})
    assert r.status_code == 200
    return {"Origin": ORIGIN, "X-CSRF-Token": r.json()["csrf"]}


def test_contrato_y_auditoria(cliente, entrada):
    c, _, db = cliente
    h = login(c)
    r = c.post("/predecir", json=entrada, headers=h)
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["id_prediccion"] and 0 <= out["probabilidad"] <= 1 and not out["respaldo"]
    persistido = db.obtener("predicciones", out["id_prediccion"])
    assert persistido["version_modelo"] == out["version_modelo"] == "1"
    assert persistido["run_id"] == out["run_id"]
    assert len(persistido["snapshot_sha256"]) == 64 and len(persistido["tablas_gold"]) == 3
    assert persistido["entradas"]["cod_canton"] == entrada["cod_canton"]
    assert persistido["latencia_ms"] >= 0 and persistido["timestamp"]


def test_api_acepta_el_pipeline_original_pset3(cliente, entrada):
    from api.esquemas import Solicitud, marco
    from src.comparar_campeones import cargar_original
    from src.politica import FIN_TRAIN_PSET3, SHA_PSET3

    c, reg, db = cliente
    modelo, meta = cargar_original(3)
    reg.version = Version(modelo, meta["version"], meta["run_id"], meta["umbral"],
                          SHA_PSET3, "ECU911.OBT.OBT_EMERGENCIAS_CANTON_DIA", FIN_TRAIN_PSET3, "pset3")
    referencia = marco([Solicitud.model_validate(entrada).model_dump(exclude={"fecha"})])
    respuesta = c.post("/predecir", json=entrada, headers=login(c))
    assert respuesta.status_code == 200
    prediccion = respuesta.json()
    assert prediccion["run_id"] == meta["run_id"]
    assert prediccion["probabilidad"] == pytest.approx(modelo.predict_proba(referencia)[0, 1])
    assert db.obtener("predicciones", prediccion["id_prediccion"])["run_id"] == meta["run_id"]


def test_lote_de_estres_aislado(cliente, monkeypatch):
    c, _, _ = cliente
    credencial = "token-worker-de-prueba-aislada-01234567"
    monkeypatch.setenv("WORKER_TOKEN", credencial)
    monkeypatch.setenv("OPS_SOURCE", "local")
    monkeypatch.setenv("OPS_SCENARIO", "normal")
    payload = {"lote": "E01", "desde": "2026-07-19", "hasta": "2026-08-06", "inducir": True}
    headers = {"Authorization": f"Bearer {credencial}"}
    assert c.post("/interno/lote", json=payload, headers=headers).status_code == 403
    monkeypatch.setenv("OPS_SCENARIO", "estres")
    assert c.post("/interno/lote", json={**payload, "inducir": False}, headers=headers).status_code == 403
    monkeypatch.setenv("OPS_SOURCE", "snowflake")
    assert c.post("/interno/lote", json=payload, headers=headers).status_code == 403


@pytest.mark.parametrize(("campo", "valor"), [
    ("n_emergencias", None), ("n_emergencias", "10"), ("region", "Atlántida"), ("lag_7d", -1),
])
def test_entrada_invalida(cliente, entrada, campo, valor):
    c, _, _ = cliente
    h = login(c)
    x = dict(entrada)
    if valor is None:
        x.pop(campo)
    else:
        x[campo] = valor
    r = c.post("/predecir", json=x, headers=h)
    assert r.status_code == 422 and any(campo in err["loc"] for err in r.json()["detail"])
    assert all("input" not in err for err in r.json()["detail"])


def test_fallback(cliente, entrada, monkeypatch):
    c, reg, _ = cliente
    h = login(c)
    monkeypatch.setenv("FORZAR_RESPALDO", "1")
    f = c.post("/predecir", json=entrada, headers=h)
    assert f.status_code == 200 and f.json()["motivo_respaldo"] == "interruptor_respaldo"
    assert f.json()["probabilidad"] is None and f.json()["version_modelo"] == "regla-estacional-v1"
    monkeypatch.setenv("FORZAR_RESPALDO", "0")
    reg.version = None
    assert not c.get("/salud").json()["modelo_cargado"]
    assert c.post("/predecir", json=entrada, headers=h).json()["motivo_respaldo"] == "modelo_no_disponible"


def test_permisos_csrf_sesion_y_cabeceras(cliente, entrada, monkeypatch):
    c, _, _ = cliente
    assert c.get("/tablero").status_code == 401
    h = login(c, "lector")
    assert c.post("/predecir", json=entrada, headers=h).status_code == 403
    h = login(c)
    assert c.post("/predecir", json=entrada, headers={"Origin": ORIGIN}).status_code == 403
    assert c.post("/predecir", json=entrada, headers={**h, "Origin": "https://otro.example"}).status_code == 403
    monkeypatch.setenv("WORKER_TOKEN", "w"*40)
    monkeypatch.setenv("APPROVAL_TOKEN", "a"*40)
    assert c.post("/interno/decidir", json={"evento": "a"*32, "aprueba": True, "motivo": "prueba",
                                          "persona": "test"}, headers={"Authorization": "Bearer "+"w"*40}).status_code == 403
    pagina = c.get("/")
    assert "frame-ancestors 'none'" in pagina.headers["Content-Security-Policy"]
    assert pagina.headers["Cache-Control"] == "no-store"
    assert c.post("/salir", json={}, headers=h).status_code == 200
    assert c.get("/modelo").status_code == 401


def test_credenciales_limite_y_tamano(cliente):
    c, _, _ = cliente
    for _ in range(5):
        r = c.post("/sesion", json={"usuario": "operador", "clave": "incorrecta"}, headers={"Origin": ORIGIN})
        assert r.status_code == 401
    assert c.post("/sesion", json={"usuario": "operador", "clave": "incorrecta"},
                  headers={"Origin": ORIGIN}).status_code == 429
    assert c.post("/sesion", json={"usuario": "operador", "clave": "z"*18000},
                  headers={"Origin": ORIGIN}).status_code == 413
