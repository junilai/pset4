"""
Construye la referencia del champion (una vez, y de nuevo si se promueve otro modelo):

  monitoreo/referencia.json      distribución de entrenamiento por feature (deriva),
                                 métricas por pliegue de la CV del PSet 3 (umbrales de alerta)
                                 y distribución de los scores fuera de pliegue.
  api/recursos/umbrales_p90.csv  P90 por (cantón, día de la semana) del entrenamiento:
                                 definición del target y respaldo (regla estacional) de la API.
  api/recursos/categorias.json   categorías permitidas en la API (cantones y regiones vistos).

Uso:  python -m monitoreo.referencia            (lee la OBT de Snowflake o el CSV de respaldo)
      python -m monitoreo.referencia --sin-cv   (solo recalcula la distribución; reutiliza la CV)
"""
from __future__ import annotations

import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone

from monitoreo.deriva import construir_referencia
from src.datos import RAIZ, cargar_obt, construir_dataset, dividir_train_test, umbrales_p90
from src.operacion import metricas_lote
from src.pipeline import NOMBRE_MODELO, configurar_mlflow, evaluar_cv

warnings.filterwarnings("ignore")


def main():
    mlflow = configurar_mlflow()
    client = mlflow.MlflowClient()
    version = client.get_model_version_by_alias(NOMBRE_MODELO, "champion")
    umbral = float(version.tags["umbral_decision"])
    champion = mlflow.sklearn.load_model(f"models:/{NOMBRE_MODELO}@champion")
    print(f"champion: versión {version.version} (run {version.run_id}), umbral {umbral:.3f}")

    obt, meta = cargar_obt()
    train, _ = dividir_train_test(construir_dataset(obt))

    # 1) P90 del entrenamiento (target y respaldo de la API) y categorías permitidas
    recursos = RAIZ / "api" / "recursos"
    recursos.mkdir(parents=True, exist_ok=True)
    umbrales_p90(train).reset_index().to_csv(recursos / "umbrales_p90.csv", index=False)
    categorias = {"cod_canton": sorted(train["cod_canton"].astype(str).unique()),
                  "region": sorted(train["region"].astype(str).unique())}
    (recursos / "categorias.json").write_text(json.dumps(categorias, ensure_ascii=False, indent=1),
                                              encoding="utf-8")

    # 2) Distribución de entrenamiento por feature
    ref = construir_referencia(train)

    archivo = RAIZ / "monitoreo" / "referencia.json"
    if "--sin-cv" in sys.argv and archivo.exists():      # reutiliza la CV ya calculada (~6 min)
        previa = json.loads(archivo.read_text(encoding="utf-8"))
        ref.update({k: previa[k] for k in ("cv", "score", "modelo", "datos")})
        archivo.write_text(json.dumps(ref, indent=1), encoding="utf-8")
        print("Referencia de deriva actualizada; CV reutilizada.")
        return

    # 3) CV del PSet 3 con los hiperparámetros del champion: métricas por pliegue con su umbral
    cv = evaluar_cv(clone(champion), train, guardar_predicciones=True)
    pliegues = []
    for k, g in cv.predicciones.groupby("pliegue"):
        m = metricas_lote(g["y_t3"], g["score"], g["regla"], umbral)
        pliegues.append({"pliegue": int(k), **m})
    p = pd.DataFrame(pliegues)
    columnas = ["pr_auc", "tasa_alerta", "ahorro_vs_regla", "ahorro_vs_nada", "reduccion_fn", "recall"]
    ref["cv"] = {"pliegues": p.to_dict(orient="records"),
                 "media": p[columnas].mean().to_dict(),
                 "std": p[columnas].std(ddof=1).to_dict()}
    s = cv.predicciones["score"].to_numpy()
    ref["score"] = {"cortes": np.unique(np.quantile(s, np.linspace(0, 1, 11)[1:-1])).tolist()}
    cortes = np.concatenate([[-np.inf], ref["score"]["cortes"], [np.inf]])
    ref["score"]["proporciones"] = (np.histogram(s, bins=cortes)[0] / len(s)).tolist()
    ref["modelo"] = {"nombre": NOMBRE_MODELO, "version": version.version, "run_id": version.run_id,
                     "umbral_decision": umbral}
    ref["datos"] = {"tabla_origen": meta["tabla_origen"], "dataset_hash": meta["dataset_hash"],
                    "train_hasta": str(train["fecha_obj"].max().date()), "filas_train": len(train)}

    (RAIZ / "monitoreo" / "referencia.json").write_text(json.dumps(ref, indent=1), encoding="utf-8")
    print(p[["pliegue"] + columnas].round(4).to_string(index=False))
    print("media:", {k: round(v, 4) for k, v in ref["cv"]["media"].items()})
    print("std:  ", {k: round(v, 4) for k, v in ref["cv"]["std"].items()})


if __name__ == "__main__":
    main()
