"""Lógica pura de scripts/demo_operacion.py (sin API ni MLflow)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import demo_operacion as d  # noqa: E402


def test_envolver_conserva_respuesta_y_marca_tiempo():
    r = d.envolver("antes", {"3": {"version": "1"}}, "nota", ts="2026-12-02T00:00:00+00:00", modelo="m")
    assert r == {"paso": "antes", "ts": "2026-12-02T00:00:00+00:00", "nota": "nota", "modelo": "m",
                 "respuesta": {"3": {"version": "1"}}}


def test_version_en_modelo_por_horizonte():
    resp = {"3": {"version": "6"}, "7": {"version": "1"}}
    assert d.version_en_modelo(resp, 3) == "6" and d.version_en_modelo(resp, 7) == "1"
    assert d.version_en_modelo({}, 3) is None


def test_lineas_sin_lote_quita_solo_el_lote_demo():
    lineas = [json.dumps({"lote_id": "L01"}) + "\n", json.dumps({"lote_id": "DEMO"}) + "\n",
              json.dumps({"status": 200}) + "\n", "no es json\n"]
    assert d.lineas_sin_lote(lineas, "DEMO") == [lineas[0], lineas[2], lineas[3]]


def test_observacion_demo_es_valida():
    from api.esquemas import Observacion
    Observacion(**d.OBSERVACION)


def test_estado_demo_valida_lote_como_el_flow():
    import pytest
    import estado_demo
    assert estado_demo.validar_lote("L20") == "L20"
    for malo in ("L2", "20", "L20; DROP", "", None):
        with pytest.raises(ValueError):
            estado_demo.validar_lote(malo)
