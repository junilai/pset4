"""
Exporta lo que CI necesita sin servidor de MLflow (se ejecuta localmente con MLflow arriba):

  tests/fixtures/modelo/                 champion exportado con mlflow.sklearn.save_model
  tests/fixtures/modelo/metadata_registro.json   nombre, versión, run_id, umbral y métrica registrada
  tests/fixtures/test_t3.parquet         muestra fija: el año de prueba completo (entradas + y_t3)

Uso:  python -m tests.fixtures.exportar_fixtures
"""
from __future__ import annotations

import json
import shutil
import warnings
from datetime import datetime, timezone

from src.datos import RAIZ, cargar_obt, construir_dataset, dividir_train_test, etiquetar, umbrales_p90
from src.pipeline import ENTRADA, NOMBRE_MODELO, TARGET, configurar_mlflow, pr_auc

warnings.filterwarnings("ignore")
DESTINO = RAIZ / "tests" / "fixtures"


def main():
    mlflow = configurar_mlflow()
    client = mlflow.MlflowClient()
    v = client.get_model_version_by_alias(NOMBRE_MODELO, "champion")
    uri = f"models:/{NOMBRE_MODELO}/{v.version}"
    modelo = mlflow.sklearn.load_model(uri)
    firma = mlflow.models.get_model_info(uri).signature
    registrada = client.get_run(v.run_id).data.metrics["test_pr_auc"]

    ruta = DESTINO / "modelo"
    if ruta.exists():
        shutil.rmtree(ruta)
    mlflow.sklearn.save_model(modelo, str(ruta), signature=firma, serialization_format="cloudpickle")

    obt, meta = cargar_obt()
    train, test = dividir_train_test(construir_dataset(obt))
    te = etiquetar(test, umbrales_p90(train))
    muestra = te[ENTRADA + ["fecha", "umbral_p90", TARGET]]
    muestra.to_parquet(DESTINO / "test_t3.parquet", index=False)
    recalculada = pr_auc(muestra[TARGET], modelo.predict_proba(muestra[ENTRADA])[:, 1])

    (ruta / "metadata_registro.json").write_text(json.dumps({
        "nombre": NOMBRE_MODELO, "version": int(v.version), "alias": "champion", "run_id": v.run_id,
        "umbral_decision": float(v.tags["umbral_decision"]), "test_pr_auc_registrada": registrada,
        "test_pr_auc_al_exportar": recalculada, "filas_muestra": len(muestra),
        "dataset_hash": meta["dataset_hash"], "exportado_en": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, indent=1), encoding="utf-8")
    print(f"v{v.version} exportado | PR-AUC registrada {registrada:.10f} | recalculada {recalculada:.10f} | "
          f"{len(muestra):,} filas")


if __name__ == "__main__":
    main()
