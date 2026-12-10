"""2. El modelo cargado reproduce la métrica registrada en MLflow sobre la muestra fija.

Muestra fija: el año de prueba completo (81.760 filas, tests/fixtures/test_t3.parquet), el mismo
sobre el que se registró test_pr_auc en el PSet 3. Tolerancia 1e-6: con las mismas versiones de
scikit-learn y numpy la predicción es determinista; solo se admiten diferencias de redondeo de
punto flotante entre sistemas operativos (Windows local vs Linux en CI), del orden de 1e-12.
Una diferencia mayor indica otro modelo, otra preparación de datos u otra versión de librerías.
"""
import mlflow
import pytest

from src.pipeline import ENTRADA, TARGET, pr_auc
from tests.conftest import FIXTURES

TOLERANCIA = 1e-6


@pytest.fixture(scope="module")
def modelo():
    return mlflow.sklearn.load_model(str(FIXTURES / "modelo"))


def test_reproduce_pr_auc_registrada(modelo, muestra, metadata):
    score = modelo.predict_proba(muestra[ENTRADA])[:, 1]
    assert pr_auc(muestra[TARGET], score) == pytest.approx(metadata["test_pr_auc_registrada"], abs=TOLERANCIA)


def test_supera_a_la_regla_de_negocio(modelo, muestra):
    """El champion debe superar a la línea base de negocio en la misma muestra."""
    score = modelo.predict_proba(muestra[ENTRADA])[:, 1]
    regla = muestra["media_mismo_dia_4s"] / (muestra["media_mismo_dia_4s"] + muestra["umbral_p90"])
    assert pr_auc(muestra[TARGET], score) > pr_auc(muestra[TARGET], regla.fillna(0))


def test_api_usa_el_mismo_modelo(cliente, muestra, modelo):
    """La probabilidad que devuelve la API es la del modelo (misma preparación de entradas)."""
    from tests.conftest import a_payload
    filas = muestra.sample(200, random_state=7)
    r = cliente.post("/predecir_lote", json={"registros": [a_payload(f) for _, f in filas.iterrows()]})
    api = [p["probabilidad"] for p in r.json()["predicciones"]]
    directo = modelo.predict_proba(filas[ENTRADA])[:, 1]
    assert api == pytest.approx(list(directo), abs=1e-9)
