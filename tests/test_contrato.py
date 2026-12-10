"""1. Contrato de la API: entrada válida -> 200 con el esquema esperado; entradas inválidas -> 422."""
import copy

import pytest
from mlflow.models import Model

from api.esquemas import COLUMNAS_MODELO, EntradaPrediccion
from tests.conftest import FIXTURES

CAMPOS_SALIDA = {"id_prediccion", "cod_canton", "fecha", "fecha_objetivo", "probabilidad", "umbral",
                 "decision", "accion", "modelo", "version_modelo", "alias", "run_id", "respaldo",
                 "motivo_respaldo", "latencia_ms"}


def test_esquema_coincide_con_firma_de_mlflow():
    """El esquema de Pydantic tiene exactamente las columnas y tipos de la firma registrada."""
    firma = Model.load(str(FIXTURES / "modelo")).signature
    tipos_firma = {c.name: c.type.name for c in firma.inputs.inputs}
    assert list(tipos_firma) == COLUMNAS_MODELO
    equivalencias = {"string": str, "long": int, "boolean": bool, "double": float}
    campos = EntradaPrediccion.model_fields
    for col, tipo in tipos_firma.items():
        anotacion = campos[col].annotation
        assert equivalencias[tipo] is anotacion or equivalencias[tipo] in getattr(anotacion, "__args__", ()) \
            or (tipo == "string" and col == "region"), f"{col}: firma {tipo} vs esquema {anotacion}"


def test_entrada_valida_200(cliente, payload):
    r = cliente.post("/predecir", json=payload)
    assert r.status_code == 200, r.text
    cuerpo = r.json()
    assert set(cuerpo) == CAMPOS_SALIDA
    assert 0 <= cuerpo["probabilidad"] <= 1
    assert cuerpo["decision"] in ("alertar", "operacion_normal")
    assert cuerpo["version_modelo"] is not None and cuerpo["respaldo"] is False
    assert cuerpo["fecha_objetivo"] > cuerpo["fecha"]          # t+3


def test_lote_valido_200(cliente, muestra):
    from tests.conftest import a_payload
    regs = [a_payload(f) for _, f in muestra.head(50).iterrows()]
    r = cliente.post("/predecir_lote?lote=1", json={"registros": regs})
    assert r.status_code == 200, r.text
    assert r.json()["n"] == 50
    assert len({p["id_prediccion"] for p in r.json()["predicciones"]}) == 50


def _campo_fallido(r) -> set:
    return {c["campo"] for c in r.json()["campos"]}


def test_campo_faltante_422(cliente, payload):
    p = copy.deepcopy(payload)
    del p["n_emergencias"]
    r = cliente.post("/predecir", json=p)
    assert r.status_code == 422
    assert "n_emergencias" in _campo_fallido(r)


@pytest.mark.parametrize("campo,valor", [("n_emergencias", "muchas"), ("dia_semana_obj", "lunes"),
                                         ("es_feriado_t3", "quizas"), ("lag_7d", [1, 2])])
def test_tipo_incorrecto_422(cliente, payload, campo, valor):
    p = copy.deepcopy(payload)
    p[campo] = valor
    r = cliente.post("/predecir", json=p)
    assert r.status_code == 422
    assert campo in _campo_fallido(r)


@pytest.mark.parametrize("campo,valor", [("region", "Galápagos Norte"), ("cod_canton", "9999")])
def test_categoria_desconocida_422(cliente, payload, campo, valor):
    p = copy.deepcopy(payload)
    p[campo] = valor
    r = cliente.post("/predecir", json=p)
    assert r.status_code == 422
    assert campo in _campo_fallido(r)


@pytest.mark.parametrize("campo,valor", [("mes_obj", 13), ("dia_semana", 0), ("n_emergencias", -1),
                                         ("media_prev_7d", 1e9)])
def test_fuera_de_rango_422(cliente, payload, campo, valor):
    p = copy.deepcopy(payload)
    p[campo] = valor
    r = cliente.post("/predecir", json=p)
    assert r.status_code == 422
    assert campo in _campo_fallido(r)


def test_campo_extra_422(cliente, payload):
    r = cliente.post("/predecir", json={**payload, "obj_n_emergencias_t3": 500})   # el target no se acepta
    assert r.status_code == 422


def test_salud_y_modelo(cliente, metadata):
    s = cliente.get("/salud").json()
    assert s["estado"] == "ok" and s["modelo_cargado"] and s["modo"] == "modelo"
    m = cliente.get("/modelo").json()
    assert m["version"] == metadata["version"] and m["run_id"] == metadata["run_id"]
    assert m["umbral_decision"] == pytest.approx(metadata["umbral_decision"])
