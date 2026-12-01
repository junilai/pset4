"""El modelo fixture (champion exportado) se carga sin MLflow y reproduce su métrica."""
import json
from pathlib import Path

import mlflow.sklearn
import pandas as pd
import pytest

from src.datos import COLUMNAS_X
from src.experimento import _pr_auc

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module", params=[3, 7], ids=["t3", "t7"])
def caso(request):
    h = request.param
    modelo = mlflow.sklearn.load_model(str(FIXTURES / f"modelo_t{h}"))
    muestra = pd.read_parquet(FIXTURES / f"muestra_t{h}.parquet")
    return h, modelo, muestra


def test_modelo_reproduce_metrica_registrada(caso):
    """PR-AUC sobre la muestra fija == la guardada al exportar (y logueada en el run del champion).

    La predicción es determinista (HistGradientBoosting no tiene aleatoriedad en inferencia), así
    que solo cabe ruido numérico de punto flotante entre plataformas/BLAS: una tolerancia absoluta
    de 1e-6 es varios órdenes mayor a ese ruido y mucho menor a cualquier cambio real del modelo
    (un modelo distinto mueve la PR-AUC en el orden de 1e-3 o más).
    """
    h, modelo, muestra = caso
    esperado = json.loads((FIXTURES / "metricas.json").read_text())[f"t{h}"]["pr_auc_muestra"]
    pr = _pr_auc(muestra["y"].to_numpy(), modelo.predict_proba(muestra[COLUMNAS_X])[:, 1])
    assert pr == pytest.approx(esperado, abs=1e-6)


def test_muestra_tiene_columnas_y_target(caso):
    _, _, muestra = caso
    assert list(muestra.columns) == COLUMNAS_X + ["y"]
    assert len(muestra) == 5_000
    assert set(muestra["y"].unique()) == {0, 1}


def test_probabilidades_validas(caso):
    _, modelo, muestra = caso
    p = modelo.predict_proba(muestra[COLUMNAS_X])[:, 1]
    assert ((p >= 0) & (p <= 1)).all()
