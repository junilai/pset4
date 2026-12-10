"""Reglas de dominio del modelo, evaluadas en promedio sobre la muestra fija.

HistGradientBoosting no es monótono fila a fila, por eso se compara la probabilidad MEDIA
sobre las 5,000 filas, no cada predicción.
"""
from pathlib import Path

import mlflow.sklearn
import pandas as pd
import pytest

from src.datos import COLUMNAS_X

FIXTURES = Path(__file__).parent / "fixtures"
NIVEL_RECIENTE = ["prom_4_mismo_dia", "media_prev_7d", "media_prev_28d",
                  "lag_1d", "lag_7d", "lag_14d", "lag_28d"]


@pytest.fixture(scope="module", params=[3, 7], ids=["t3", "t7"])
def caso(request):
    h = request.param
    modelo = mlflow.sklearn.load_model(str(FIXTURES / f"modelo_t{h}"))
    muestra = pd.read_parquet(FIXTURES / f"muestra_t{h}.parquet")[COLUMNAS_X]
    return modelo, muestra


def _media(modelo, x) -> float:
    return float(modelo.predict_proba(x)[:, 1].mean())


def test_mas_nivel_reciente_no_baja_prob_media(caso):
    """Subir 1.5x el nivel reciente (promedio del mismo día, medias y lags) no baja la media."""
    modelo, muestra = caso
    alto = muestra.copy()
    alto[NIVEL_RECIENTE] = alto[NIVEL_RECIENTE] * 1.5
    assert _media(modelo, alto) >= _media(modelo, muestra)


def test_feriado_objetivo_no_baja_prob_media(caso):
    """Marcar `es_feriado_obj = 1` en toda la muestra no baja la media frente a `= 0`."""
    modelo, muestra = caso
    con = muestra.assign(es_feriado_obj=1)
    sin = muestra.assign(es_feriado_obj=0)
    assert _media(modelo, con) >= _media(modelo, sin)
