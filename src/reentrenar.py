"""
Reentrenamiento, promoción y rollback (secciones 4 y 7).

Ventana de entrenamiento: TODO el histórico del entrenamiento original + los lotes de producción
cuyo target ya llegó, con peso 3 para los lotes recientes. Motivo: 4 años de historia sostienen la
estacionalidad anual (fiestas cantonales, feriados) que una ventana móvil corta perdería, y el peso
3 da a los meses nuevos más influencia sin que un solo mes anómalo domine (con pesos de 20-100 o con
una ventana de solo 3 meses el challenger empeoró en la exploración: docs/cambios.md).
El lote de evaluación (el etiquetado más reciente) NO entra al entrenamiento: ni el champion ni el
challenger lo vieron.

Preparación: la misma de src/pipeline.py (PerfilCantonal + ColumnTransformer). Hiperparámetros:
los del champion (se clona su pipeline), sin repetir el tuning. Target: definición fija del PSet 1
(P90 del entrenamiento original), para que champion y challenger se midan contra el mismo target.

Regla de promoción: el challenger se promueve si, en el mismo lote de evaluación,
    reduccion_fn(challenger) - reduccion_fn(champion) > 1 desviación de la CV (0,035)
    y su PR-AUC no cae más de 1 desviación de la CV (0,040) frente al champion.
La regla solo RECOMIENDA: una persona aprueba o rechaza en la pausa de reentrenamiento.yml.

Uso:
  python -m src.reentrenar entrenar --lote-eval 10 --motivo "desempeno: sin_ahorro"
  python -m src.reentrenar decidir --version 3 --aprobar true --motivo "..." --responsable "..."
  python -m src.reentrenar rollback [--version 2]          (sin versión: vuelve a la del alias 'anterior')
"""
from __future__ import annotations

import argparse
import json
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.base import clone

from src import snowflake_io as sf
from src.datos import RAIZ, _cargar_env, cargar_obt, construir_dataset, dividir_train_test, etiquetar, umbrales_p90
from src.operacion import metricas_lote
from src.pipeline import (ENTRADA, NOMBRE_MODELO, TARGET, configurar_mlflow, contexto_git,
                          parametros_datos)
from src.simulacion import salida_kestra

warnings.filterwarnings("ignore")
PESO_RECIENTE = 3.0


def _referencia() -> dict:
    return json.loads((RAIZ / "monitoreo" / "referencia.json").read_text(encoding="utf-8"))


def _lotes(condicion: str) -> pd.DataFrame:
    df = sf.leer(f"SELECT * FROM {sf.ESQUEMA}.LOTES_SIMULACION WHERE {condicion}")
    df["fecha"] = pd.to_datetime(df["fecha"])
    df["fecha_obj"] = pd.to_datetime(df["fecha_obj"])
    for c in ("es_feriado", "es_feriado_t3", "es_fin_de_semana_obj"):
        df[c] = df[c].astype(bool)
    for c in ("dia_semana", "dia_semana_obj", "mes_obj", "n_emergencias"):
        df[c] = df[c].astype("int64")
    df["cod_canton"] = df["cod_canton"].astype("string")
    df["region"] = df["region"].astype("string")
    return df


def regla_promocion(m_champ: dict, m_chall: dict, ref: dict) -> tuple[bool, str]:
    sd_neg, sd_tec = ref["cv"]["std"]["reduccion_fn"], ref["cv"]["std"]["pr_auc"]
    delta = m_chall["reduccion_fn"] - m_champ["reduccion_fn"]
    caida = m_champ["pr_auc"] - m_chall["pr_auc"]
    if delta <= sd_neg:
        return False, (f"No promover: la reducción de FN del challenger supera a la del champion en {delta:+.4f}, "
                       f"que no es mayor a 1 desviación de la CV ({sd_neg:.4f})")
    if caida > sd_tec:
        return False, f"No promover: el PR-AUC del challenger cae {caida:.4f} (> 1 desviación de la CV, {sd_tec:.4f})"
    return True, (f"Promover: reducción de FN {delta:+.4f} sobre el champion (> {sd_neg:.4f}) "
                  f"y PR-AUC sin caída relevante ({-caida:+.4f})")


def entrenar(lote_eval: int, motivo: str) -> dict:
    mlflow = configurar_mlflow()
    client = mlflow.MlflowClient()
    ref = _referencia()
    v_champ = client.get_model_version_by_alias(NOMBRE_MODELO, "champion")
    umbral = float(v_champ.tags["umbral_decision"])
    champion = mlflow.sklearn.load_model(f"models:/{NOMBRE_MODELO}/{v_champ.version}")

    obt, meta = cargar_obt()
    train, _ = dividir_train_test(construir_dataset(obt))
    u = umbrales_p90(train)
    hist = etiquetar(train, u)
    recientes = etiquetar(_lotes(f"LOTE < {int(lote_eval)}"), u)
    evaluacion = etiquetar(_lotes(f"LOTE = {int(lote_eval)}"), u)
    X = pd.concat([hist[ENTRADA + [TARGET]], recientes[ENTRADA + [TARGET]]], ignore_index=True)
    peso = np.r_[np.ones(len(hist)), np.full(len(recientes), PESO_RECIENTE)]

    t0 = datetime.now(timezone.utc)
    challenger = clone(champion).fit(X[ENTRADA], X[TARGET], modelo__sample_weight=peso)
    seg = (datetime.now(timezone.utc) - t0).total_seconds()

    regla = (evaluacion["media_mismo_dia_4s"].fillna(0) > evaluacion["umbral_p90"]).to_numpy()
    y = evaluacion[TARGET].to_numpy()
    m_champ = metricas_lote(y, champion.predict_proba(evaluacion[ENTRADA])[:, 1], regla, umbral)
    m_chall = metricas_lote(y, challenger.predict_proba(evaluacion[ENTRADA])[:, 1], regla, umbral)
    promover, razon = regla_promocion(m_champ, m_chall, ref)
    disparo = motivo.split(":")[0].strip() or "manual"

    from mlflow.models import infer_signature
    with mlflow.start_run(run_name=f"reentrenamiento_lote{lote_eval}") as run:
        mlflow.set_tags({"fase": "reentrenamiento", "familia": "hist_gradient_boosting", "rol": "challenger",
                         "modelo": "hist_gradient_boosting", "motivo_disparo": motivo, "tipo_disparo": disparo,
                         "lote_evaluacion": str(lote_eval), "champion_version": v_champ.version,
                         "champion_run_id": v_champ.run_id, "recomendacion": "promover" if promover else "no_promover",
                         **contexto_git()})
        mlflow.log_params({**parametros_datos(meta, train), "ventana": "historico + lotes etiquetados (peso reciente)",
                           "peso_lotes_recientes": PESO_RECIENTE, "lotes_recientes": f"1..{lote_eval - 1}",
                           "filas_historico": len(hist), "filas_lotes_recientes": len(recientes),
                           "umbral_decision": umbral, "hiperparametros": "los del champion (sin tuning)",
                           **{f"hp_{k}": v for k, v in challenger.named_steps["modelo"].get_params().items()
                              if isinstance(v, (int, float, str, bool, type(None)))}})
        mlflow.log_metrics({**{f"eval_champion_{k}": float(v) for k, v in m_champ.items()},
                            **{f"eval_challenger_{k}": float(v) for k, v in m_chall.items()},
                            "delta_reduccion_fn": m_chall["reduccion_fn"] - m_champ["reduccion_fn"],
                            "delta_pr_auc": m_chall["pr_auc"] - m_champ["pr_auc"],
                            "cv_std_reduccion_fn": ref["cv"]["std"]["reduccion_fn"],
                            "seg_entrenamiento": seg})
        ejemplo = X[ENTRADA].head(5)
        mlflow.sklearn.log_model(challenger, name="modelo", input_example=ejemplo,
                                 signature=infer_signature(ejemplo, challenger.predict_proba(ejemplo)),
                                 pyfunc_predict_fn="predict_proba", serialization_format="cloudpickle",
                                 code_paths=[str(RAIZ / "src")])
        run_id = run.info.run_id

    nueva = mlflow.register_model(f"runs:/{run_id}/modelo", NOMBRE_MODELO)
    client.set_registered_model_alias(NOMBRE_MODELO, "challenger", nueva.version)
    for k, v in {"modelo": "hist_gradient_boosting", "umbral_decision": umbral, "origen": "reentrenamiento",
                 "lote_evaluacion": lote_eval, "motivo_disparo": motivo,
                 "recomendacion": "promover" if promover else "no_promover", "estado": "pendiente_aprobacion"}.items():
        client.set_model_version_tag(NOMBRE_MODELO, nueva.version, k, str(v))

    print(f"Challenger v{nueva.version} (run {run_id}) entrenado en {seg:.0f}s con {len(hist):,} filas históricas "
          f"+ {len(recientes):,} de lotes 1..{lote_eval - 1} (peso {PESO_RECIENTE:g})")
    print(f"Lote de evaluación {lote_eval}: champion v{v_champ.version} PR-AUC {m_champ['pr_auc']:.4f} "
          f"red. FN {m_champ['reduccion_fn']:+.4f} costo {m_champ['costo']} | challenger PR-AUC {m_chall['pr_auc']:.4f} "
          f"red. FN {m_chall['reduccion_fn']:+.4f} costo {m_chall['costo']}")
    print("Regla de promoción ->", razon)
    res = {"version_challenger": int(nueva.version), "run_id": run_id, "version_champion": int(v_champ.version),
           "lote_evaluacion": lote_eval, "recomendacion": "promover" if promover else "no_promover", "razon": razon,
           "champion_pr_auc": m_champ["pr_auc"], "challenger_pr_auc": m_chall["pr_auc"],
           "champion_reduccion_fn": m_champ["reduccion_fn"], "challenger_reduccion_fn": m_chall["reduccion_fn"],
           "champion_costo": m_champ["costo"], "challenger_costo": m_chall["costo"]}
    salida_kestra(**res)
    return res


def decidir(version: int, aprobar: bool, motivo: str, responsable: str) -> None:
    mlflow = configurar_mlflow()
    client = mlflow.MlflowClient()
    v = client.get_model_version(NOMBRE_MODELO, str(version))
    champ = client.get_model_version_by_alias(NOMBRE_MODELO, "champion")
    ahora = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if aprobar:
        client.set_registered_model_alias(NOMBRE_MODELO, "anterior", champ.version)     # para rollback
        client.set_registered_model_alias(NOMBRE_MODELO, "champion", str(version))
        estado = "aprobado"
        print(f"APROBADO por {responsable}: champion v{champ.version} -> v{version}. "
              f"La API lo toma en <= 30 s sin reconstruir la imagen. Rollback: alias 'anterior' = v{champ.version}")
    else:
        estado = "rechazado"
        print(f"RECHAZADO por {responsable}: el champion sigue en v{champ.version}. Motivo: {motivo}")
    # el alias challenger solo apunta a una versión pendiente de decisión
    if client.get_registered_model(NOMBRE_MODELO).aliases.get("challenger") == str(version):
        client.delete_registered_model_alias(NOMBRE_MODELO, "challenger")
    for k, val in {"estado": estado, "motivo_decision": motivo, "decidido_por": responsable,
                   "decidido_en": ahora}.items():
        client.set_model_version_tag(NOMBRE_MODELO, str(version), k, val)
        client.set_tag(v.run_id, "decision" if k == "estado" else k, val)
    salida_kestra(decision=estado, version=version, champion=version if aprobar else int(champ.version))


def rollback(version: int | None) -> None:
    mlflow = configurar_mlflow()
    client = mlflow.MlflowClient()
    actual = client.get_model_version_by_alias(NOMBRE_MODELO, "champion")
    destino = str(version) if version else client.get_model_version_by_alias(NOMBRE_MODELO, "anterior").version
    client.set_registered_model_alias(NOMBRE_MODELO, "anterior", actual.version)
    client.set_registered_model_alias(NOMBRE_MODELO, "champion", destino)
    client.set_model_version_tag(NOMBRE_MODELO, destino, "rollback_desde",
                                 f"v{actual.version} ({datetime.now(timezone.utc).isoformat(timespec='seconds')})")
    print(f"Rollback: champion v{actual.version} -> v{destino} (alias 'anterior' = v{actual.version}). "
          f"GET /modelo lo refleja en <= 30 s sin reconstruir la imagen.")


def main():
    _cargar_env()
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("entrenar")
    e.add_argument("--lote-eval", type=int, required=True)
    e.add_argument("--motivo", default="manual")
    d = sub.add_parser("decidir")
    d.add_argument("--version", type=int, required=True)
    d.add_argument("--aprobar", choices=["true", "false"], required=True)
    d.add_argument("--motivo", default="")
    d.add_argument("--responsable", default="sin_nombre")
    r = sub.add_parser("rollback")
    r.add_argument("--version", type=int)
    a = ap.parse_args()
    if a.cmd == "entrenar":
        entrenar(a.lote_eval, a.motivo)
    elif a.cmd == "decidir":
        decidir(a.version, a.aprobar == "true", a.motivo, a.responsable)
    else:
        rollback(a.version)


if __name__ == "__main__":
    main()
