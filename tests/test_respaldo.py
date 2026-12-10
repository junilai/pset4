"""4. Respaldo (fallback) e interruptor.

- Si el modelo no carga, la API responde con la regla estacional (línea base de negocio del
  PSet 3) e indica respaldo=true.
- El interruptor (POST /admin/respaldo con X-Admin-Token) obliga a usar la regla aunque el
  modelo esté cargado; sin token válido responde 401.
"""
import pandas as pd
import pytest

import api.main as main
from api.modelo import GestorModelo, ReglaRespaldo


@pytest.fixture
def gestor_sin_modelo(monkeypatch):
    monkeypatch.setenv("MODELO_URI", "models:/modelo-inexistente@champion")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:9")      # nadie escucha: falla rápido
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_TIMEOUT", "3")
    g = GestorModelo()
    g.cargar(forzar=True)
    original = main.gestor
    monkeypatch.setattr(main, "gestor", g)
    yield g
    main.gestor = original


def test_modelo_no_carga_usa_regla(cliente, payload, gestor_sin_modelo):
    assert gestor_sin_modelo.modelo is None and gestor_sin_modelo.error_carga
    s = cliente.get("/salud").json()
    assert s["estado"] == "degradado" and s["modo"] == "respaldo" and not s["modelo_cargado"]
    r = cliente.post("/predecir", json=payload)
    assert r.status_code == 200
    cuerpo = r.json()
    assert cuerpo["respaldo"] is True and cuerpo["modelo"] == "regla_estacional"
    assert cuerpo["motivo_respaldo"].startswith("modelo_no_disponible")
    assert cuerpo["version_modelo"] is None


def test_regla_de_respaldo_es_la_linea_base(payload):
    """La decisión del respaldo es exactamente la regla: media de 4 mismos días > P90."""
    regla = ReglaRespaldo()
    x = pd.DataFrame([payload])
    p90 = regla.p90[(payload["cod_canton"], payload["dia_semana_obj"])]
    for m, alerta in [(p90 * 1.2, True), (p90 * 0.8, False)]:
        x["media_mismo_dia_4s"] = m
        assert bool(regla.predecir(x)[0] > ReglaRespaldo.umbral) is alerta


def test_interruptor_requiere_token(cliente):
    assert cliente.post("/admin/respaldo", json={"activar": True}).status_code == 401
    assert cliente.post("/admin/respaldo", json={"activar": True},
                        headers={"X-Admin-Token": "otro"}).status_code == 401


def test_interruptor_activa_y_desactiva_respaldo(cliente, payload):
    h = {"X-Admin-Token": "token-de-prueba"}
    try:
        assert cliente.post("/admin/respaldo", json={"activar": True}, headers=h).json()["modo"] == "respaldo"
        r = cliente.post("/predecir", json=payload).json()
        assert r["respaldo"] is True and r["motivo_respaldo"] == "interruptor_activado"
    finally:
        cliente.post("/admin/respaldo", json={"activar": False}, headers=h)
    r = cliente.post("/predecir", json=payload).json()
    assert r["respaldo"] is False and r["version_modelo"] is not None
