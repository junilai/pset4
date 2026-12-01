"""Exporta los fixtures de prueba: champion de cada horizonte + muestra fija del hold-out.

Necesita MLflow arriba (el CI no lo ve, por eso el modelo se guarda en tests/fixtures/).
Por horizonte:
  - guarda `models:/ecu911-t{h}-modelo@champion` con su firma y el código de `src/`;
  - guarda 5,000 filas del hold-out (random_state=42) con el target `y` (P90 del entrenamiento);
  - calcula la PR-AUC de la muestra, la anota en `metricas.json` y la loguea en el run del champion.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from src.datos import COLUMNAS_X, cargar_obt, construir_tabla_modelado  # noqa: E402
from src.experimento import _pr_auc, configurar_mlflow  # noqa: E402
from src.validacion import etiquetar, separar_holdout, tabla_p90  # noqa: E402

DESTINO = RAIZ / "tests" / "fixtures"
N_MUESTRA = 5_000
SEED = 42


def main() -> None:
    configurar_mlflow()
    cliente = MlflowClient()
    obt, _ = cargar_obt()
    metricas: dict[str, dict] = {}
    for h in (3, 7):
        nombre = f"ecu911-t{h}-modelo"
        mv = cliente.get_model_version_by_alias(nombre, "champion")
        uri = f"models:/{nombre}@champion"
        modelo = mlflow.sklearn.load_model(uri)
        firma = mlflow.models.get_model_info(uri).signature

        train, test = separar_holdout(construir_tabla_modelado(obt, h), h)
        test = test.assign(y=etiquetar(test, tabla_p90(train)))
        muestra = test.sample(N_MUESTRA, random_state=SEED).reset_index(drop=True)[COLUMNAS_X + ["y"]]
        muestra.to_parquet(DESTINO / f"muestra_t{h}.parquet", index=False)

        pr = _pr_auc(muestra["y"].to_numpy(), modelo.predict_proba(muestra[COLUMNAS_X])[:, 1])
        ruta = DESTINO / f"modelo_t{h}"
        if ruta.exists():
            shutil.rmtree(ruta)
        mlflow.sklearn.save_model(modelo, str(ruta), code_paths=[str(RAIZ / "src")],
                                  serialization_format="cloudpickle", signature=firma)
        cliente.log_metric(mv.run_id, "pr_auc_muestra_fixture", pr)
        metricas[f"t{h}"] = {"pr_auc_muestra": pr, "run_id": mv.run_id, "version": str(mv.version),
                             "filas": len(muestra), "prevalencia": float(muestra["y"].mean())}
        print(f"t+{h}: run_id={mv.run_id} v{mv.version} pr_auc_muestra={pr:.6f}")
    (DESTINO / "metricas.json").write_text(json.dumps(metricas, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
