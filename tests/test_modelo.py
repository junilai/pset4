import json
from pathlib import Path

import mlflow
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from src.datos import COLUMNAS_X

DATA = Path(__file__).parent / "fixtures"


def test_modelo_exportado_reproduce_metrica_registrada():
    meta = json.loads((DATA / "metrica.json").read_text())
    paquete = str(DATA / "modelo")
    model = mlflow.sklearn.load_model(paquete)
    df = pd.read_csv(DATA / "muestra.csv", dtype={"cod_canton": str})
    assert mlflow.models.get_model_info(paquete).signature.inputs.input_names() == COLUMNAS_X
    assert len(df) == meta["tamano"] and df.fecha.min() > meta["train_end"]
    metric = average_precision_score(df.target, model.predict_proba(df[COLUMNAS_X])[:, 1])
    # 1e-6 tolera representación de punto flotante, nunca una discrepancia de método.
    assert metric == pytest.approx(meta["pr_auc_fixture"], abs=1e-6)
