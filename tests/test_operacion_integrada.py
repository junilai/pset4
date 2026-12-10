from contextlib import contextmanager
import json
from types import SimpleNamespace

import pytest

from src import snow
from src.almacen import Almacen
from src.reentrenar import Reentrenamiento


@pytest.mark.parametrize(("apto", "aprueba", "estado", "activa"), [
    (False, True, "rechazado_por_regla", "1"),
    (True, False, "rechazado", "1"),
    (True, True, "promovido", "2"),
])
def test_decision_humana_y_regla_cuantitativa(tmp_path, apto, aprueba, estado, activa):
    aliases = {"champion": "1", "challenger": "2"}

    def leer_alias(_nombre, alias):
        return SimpleNamespace(version=aliases[alias])

    def mover_alias(_nombre, alias, version):
        aliases[alias] = version

    db = Almacen(tmp_path / "reentrenamiento.db")
    db.guardar("reentrenamientos", [("evento", {
        "estado": "pendiente", "champion_version": "1", "challenger_version": "2", "regla": {"apto": apto},
    })])
    cliente = SimpleNamespace(get_model_version_by_alias=leer_alias, set_registered_model_alias=mover_alias)
    registro = SimpleNamespace(client=lambda: cliente, actual=lambda renovar: leer_alias(None, "champion"))
    flujo = Reentrenamiento(SimpleNamespace(db=db, registro=registro))
    respuesta = flujo.decidir("evento", aprueba, "Motivo de la verificación", "QA local")
    assert (respuesta["estado"], aliases["champion"]) == (estado, activa)
    assert flujo.decidir("evento", not aprueba, "Reintento", "QA local") == respuesta


def test_outbox_reintenta_el_mismo_id_si_se_pierde_la_confirmacion(tmp_path, monkeypatch):
    db = Almacen(tmp_path / "ops.db")
    db.guardar("predicciones", [("id-propio", {"probabilidad": .3, "lote": "L01"})])
    almacen_remoto = {}

    def merge(sql, args):
        assert "MERGE INTO ECU911.OPERACION.PREDICCIONES" in sql
        for registro in json.loads(args[0]):
            almacen_remoto[registro["id"]] = registro["fila"]

    def commit():
        if len(intentos) == 1:
            raise ConnectionError("Se perdió la respuesta del almacén")

    intentos = []

    @contextmanager
    def conectar():
        intentos.append(True)
        yield SimpleNamespace(cursor=cursor, commit=commit)

    @contextmanager
    def cursor():
        yield SimpleNamespace(execute=merge)

    monkeypatch.delenv("SNOWFLAKE_OPS_SCHEMA", raising=False)
    monkeypatch.setattr(snow, "conectar", conectar)
    with pytest.raises(ConnectionError):
        snow.sincronizar(db)
    assert len(db.pendientes("predicciones")) == 1
    assert snow.sincronizar(db)["predicciones"] == 1
    assert db.pendientes("predicciones") == []
    assert almacen_remoto == {"id-propio": {"probabilidad": .3, "lote": "L01"}}
