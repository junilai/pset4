"""Prepara referencia operativa y una fixture real determinística para CI."""
import argparse
from datetime import date
import hashlib
import json
import os
from pathlib import Path
import sys

import mlflow
from mlflow.models import infer_signature
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

from monitoreo.deriva import construir_perfil
from src.datos import COLUMNAS_OBT, COLUMNAS_X, TABLA_ORIGEN, _tipar, construir_tabla_modelado
from src.pipeline import construir_pipeline
from src.politica import CORTE_HISTORICO, EXPERIMENTO, GOLD, HGB_PARAMS, HORIZONTE, INICIO_REPLAY, MODELO, RUN_PSET3, SHA_PSET3, UMBRAL_ORIGINAL
from src.validacion import etiquetar, tabla_p90


def cargar(ruta):
    if ruta.suffix.lower() == ".parquet":
        df = pd.read_parquet(ruta, columns=COLUMNAS_OBT)
    else:
        df = pd.read_csv(ruta, usecols=COLUMNAS_OBT, dtype={"cod_canton": str, "cod_provincia": str})
    df = _tipar(df[COLUMNAS_OBT])
    if df[["cod_canton", "fecha"]].duplicated().any():
        raise ValueError("La OBT debe tener grano cantón-día único")
    delta = df.groupby("cod_canton", sort=False)["fecha"].diff().dropna()
    if not delta.eq(pd.Timedelta(days=1)).all():
        raise ValueError("La OBT tiene huecos en el calendario")
    return df


def sha_archivo(ruta):
    with ruta.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def serializar_firma(modelo, x):
    return infer_signature(x, modelo.predict_proba(x)[:, 1])


def registrar(modelo, x, manifest, metricas, tags):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    ejemplo = x.head(3)
    mlflow.set_experiment(EXPERIMENTO)
    with mlflow.start_run(run_name=tags["fase"]) as run:
        mlflow.log_params(manifest)
        mlflow.set_tags(tags)
        mlflow.log_metrics(metricas)
        info = mlflow.sklearn.log_model(modelo, name="pipeline", signature=serializar_firma(modelo, ejemplo),
                                       input_example=ejemplo, serialization_format="cloudpickle")
        version = mlflow.register_model(info.model_uri, MODELO)
    return str(version.version), run.info.run_id


def generar(ruta, perfil_path, fixture=None, reconstruir=False):
    obt = cargar(ruta)
    sha = sha_archivo(ruta)
    tabla = construir_tabla_modelado(obt, HORIZONTE)
    train = tabla[tabla.fecha_obj < INICIO_REPLAY]
    test = tabla[(tabla.fecha >= INICIO_REPLAY) & (tabla.fecha_obj <= CORTE_HISTORICO)]
    if len(train) == 0 or len(test) < 1000:
        raise ValueError("El snapshot debe cubrir histórico y holdout desde marzo hasta agosto de 2026")
    p90 = tabla_p90(train)
    manifest = {
        "dataset_sha256": sha, "tabla_origen": "OBT_LOCAL_CSV" if ruta.suffix.lower() == ".csv" else TABLA_ORIGEN,
        "gold": ",".join(GOLD), "fecha_corte": obt.fecha.max().date().isoformat(),
        "train_end": train.fecha_obj.max().date().isoformat(),
        "train_start": train.fecha.min().date().isoformat(), "umbral_negocio": UMBRAL_ORIGINAL,
        "horizonte": HORIZONTE, "run_pset3_referencia": RUN_PSET3,
    }
    perfil = {"manifest": manifest,
              "p90": {f"{c}:{d}": float(v) for (c, d), v in p90.items()},
              "features": construir_perfil(train), "prevalencia_train": float(etiquetar(train, p90).mean())}
    if not reconstruir and sha != SHA_PSET3:
        raise ValueError("Para el champion original la referencia debe usar el snapshot exacto de PSet 3")
    if reconstruir:
        from mlflow.tracking import MlflowClient
        x = train[COLUMNAS_X]
        modelo = construir_pipeline(HistGradientBoostingClassifier(**HGB_PARAMS), False).fit(x, etiquetar(train, p90))
        # Muestra fija por filas del holdout, independiente de las ventanas de entrenamiento.
        muestra = test.sample(n=2048, random_state=42).sort_values(["fecha", "cod_canton"])
        xm, ym = muestra[COLUMNAS_X], etiquetar(muestra, p90)
        ap = float(average_precision_score(ym, modelo.predict_proba(xm)[:, 1]))
        ap_total = float(average_precision_score(etiquetar(test, p90), modelo.predict_proba(test[COLUMNAS_X])[:, 1]))
        cliente = MlflowClient()
        versiones = cliente.search_model_versions(f"name = '{MODELO}'")
        if versiones:
            raise ValueError("La reconstrucción requiere un registro vacío e independiente del registro del equipo")
        version, run = registrar(modelo, x, {**manifest, **HGB_PARAMS},
                                 {"pr_auc_fixture": ap, "pr_auc_holdout_local": ap_total},
                                 {"fase": "reconstruccion_local", "entorno": "replay_local"})
        cliente.set_registered_model_alias(MODELO, "champion", version)
        perfil["manifest"].update({"run_id": run, "version": version, "pr_auc_holdout_local": ap_total,
                                   "pr_auc_fixture": ap})
        if fixture is not None:
            fixture.mkdir(parents=True, exist_ok=True)
            mlflow.sklearn.save_model(modelo, str(fixture / "modelo"), signature=serializar_firma(modelo, xm),
                                     input_example=xm.head(3), serialization_format="cloudpickle",
                                     pip_requirements=["mlflow==3.18.0", "scikit-learn==1.9.1",
                                                       "numpy==2.4.6", "pandas==3.1.1", "scipy==1.17.1"])
            muestra.assign(target=ym)[["fecha", *COLUMNAS_X, "target"]].to_csv(fixture / "muestra.csv", index=False)
            (fixture / "metrica.json").write_text(json.dumps({**perfil["manifest"], "tamano": len(ym)}, indent=2),
                                                 encoding="utf-8")
    perfil_path.parent.mkdir(parents=True, exist_ok=True)
    perfil_path.write_text(json.dumps(perfil, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(json.dumps(perfil["manifest"], indent=2))


def main():
    from dotenv import load_dotenv
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--perfil", type=Path, default=Path("data/perfil.json"))
    parser.add_argument("--reconstruir-local", action="store_true")
    parser.add_argument("--fixture", type=Path)
    args = parser.parse_args()
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    mlflow.set_registry_uri(os.environ["MLFLOW_TRACKING_URI"])
    generar(args.snapshot, args.perfil, args.fixture, args.reconstruir_local)


if __name__ == "__main__":
    main()
