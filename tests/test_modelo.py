import json
from pathlib import Path

import mlflow
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from src.datos import COLUMNAS_X
from src.comparar_campeones import cargar_original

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


@pytest.mark.parametrize(("horizonte", "run"), [(3, "8ef2ae5e31c94cdd856e635b91acf08f"),
                                               (7, "08a437000d7a4e0ba1d84d8f16d784ab")])
def test_campeones_originales_reproducen_referencia(horizonte, run):
    modelo, meta = cargar_original(horizonte)
    assert meta["run_id"] == run
    assert list(modelo.classes_) == [0, 1]
