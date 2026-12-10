"""3. Comportamiento de negocio que el modelo debe cumplir (dominio ECU 911).

HistGradientBoosting no tiene restricciones de monotonía, así que las propiedades se exigen
sobre una muestra fija de 3.000 cantón-días con tolerancias medidas al exportar el champion
(docs/cambios.md): un modelo que las rompa no debe llegar a producción.
"""
import mlflow
import numpy as np
import pandas as pd
import pytest

from src.pipeline import CONTEOS, ENTRADA
from tests.conftest import FIXTURES


@pytest.fixture(scope="module")
def modelo():
    return mlflow.sklearn.load_model(str(FIXTURES / "modelo"))


@pytest.fixture(scope="module")
def base(muestra):
    return muestra.sample(3000, random_state=1).reset_index(drop=True)


@pytest.fixture(scope="module")
def umbral(metadata):
    return metadata["umbral_decision"]


def _escalar_historia(df: pd.DataFrame, factor: float) -> pd.DataFrame:
    x = df.copy()
    for c in CONTEOS:
        x[c] = (x[c] * factor).round().astype(x[c].dtype) if x[c].dtype.kind == "i" else x[c] * factor
    return x


def _historia_en(df: pd.DataFrame, veces_p90: float) -> pd.DataFrame:
    x = df.copy()
    v = veces_p90 * x["umbral_p90"]
    for c in CONTEOS:
        x[c] = v.round().astype(x[c].dtype) if x[c].dtype.kind == "i" else v
    return x


def test_mas_emergencias_recientes_no_reduce_la_probabilidad(modelo, base):
    """Si el cantón viene con 50% más emergencias en todos sus días previos, el riesgo de un día
    de alta demanda en t+3 no puede bajar (al menos en el 95% de los casos, y nunca en más de
    2% de los casos por más de 2 puntos)."""
    p0 = modelo.predict_proba(base[ENTRADA])[:, 1]
    p1 = modelo.predict_proba(_escalar_historia(base, 1.5)[ENTRADA])[:, 1]
    assert p1.mean() > p0.mean()
    assert np.mean(p1 >= p0 - 1e-9) >= 0.95
    assert np.mean(p1 < p0 - 0.02) <= 0.02


def test_historia_muy_por_debajo_de_su_umbral_no_alerta(modelo, base, umbral):
    """Un cantón cuyos últimos días están al 30% de su P90 no debe generar alertas (< 2%)."""
    p = modelo.predict_proba(_historia_en(base, 0.3)[ENTRADA])[:, 1]
    assert np.mean(p >= umbral) < 0.02


def test_historia_muy_por_encima_de_su_umbral_alerta(modelo, base, umbral):
    """Un cantón cuyos últimos días están al doble de su P90 debe alertar casi siempre (> 90%)."""
    p = modelo.predict_proba(_historia_en(base, 2.0)[ENTRADA])[:, 1]
    assert np.mean(p >= umbral) > 0.90


def test_feriado_en_t3_aumenta_el_riesgo(modelo, base):
    """Los feriados concentran emergencias (PSet 2 y EDA del PSet 3): marcar t+3 como feriado
    debe subir la probabilidad media de alta demanda."""
    x = base.copy()
    x["es_feriado_t3"] = True
    p0 = modelo.predict_proba(base[ENTRADA])[:, 1]
    p1 = modelo.predict_proba(x[ENTRADA])[:, 1]
    assert p1.mean() > p0.mean()


def test_la_fecha_no_cambia_la_prediccion(cliente, payload):
    """La fecha es solo trazabilidad: dos solicitudes iguales con distinta fecha dan la misma probabilidad."""
    a = cliente.post("/predecir", json=payload).json()
    b = cliente.post("/predecir", json={**payload, "fecha": "2030-01-01"}).json()
    assert a["probabilidad"] == b["probabilidad"]


def test_decision_consistente_con_umbral(cliente, muestra):
    from tests.conftest import a_payload
    regs = [a_payload(f) for _, f in muestra.sample(300, random_state=3).iterrows()]
    for p in cliente.post("/predecir_lote", json={"registros": regs}).json()["predicciones"]:
        assert (p["decision"] == "alertar") == (p["probabilidad"] >= p["umbral"])
