"""Reproduce las muestras oficiales y contrasta horizontes sobre la OBT local."""
import argparse
from collections import defaultdict
from hashlib import file_digest
import json
from pathlib import Path
import sys

import mlflow.sklearn
import pandas as pd
from sklearn.metrics import average_precision_score

from src.datos import COLUMNAS_X, RAIZ, construir_tabla_modelado
from src.metricas_operativas import ALERTA, comparar_cupo_semanal, resumen
from src.politica import INICIO_REPLAY, RUN_PSET3, UMBRAL_ORIGINAL
from src.preparar import cargar, sha_archivo
from src.validacion import etiquetar, p90_objetivo, tabla_p90

FIXTURES = RAIZ / "tests" / "fixtures"
ORIGINALES = FIXTURES / "pset3_original"
# Linux reproduce la referencia exportada. En Windows el orden de algunas
# probabilidades varía aun con las mismas versiones de NumPy y scikit-learn.
TOLERANCIA = 3e-4 if sys.platform == "win32" else 1e-6


def cargar_original(horizonte):
    procedencia = json.loads((ORIGINALES / "procedencia.json").read_text(encoding="utf-8"))
    for relativo, esperado in procedencia["sha256"].items():
        archivo = ORIGINALES / relativo
        with archivo.open("rb") as entrada:
            if file_digest(entrada, "sha256").hexdigest() != esperado:
                raise ValueError(f"Referencia del equipo modificada: {relativo}")
    meta = procedencia["modelos"][f"t{horizonte}"]
    ruta = str(ORIGINALES / f"modelo_t{horizonte}")
    firma = mlflow.models.get_model_info(ruta).signature
    if firma is None or firma.inputs.input_names() != COLUMNAS_X:
        raise ValueError("La firma original no coincide con el contrato")
    modelo = mlflow.sklearn.load_model(ruta)
    muestra = pd.read_parquet(ORIGINALES / f"muestra_t{horizonte}.parquet")
    pr_auc = float(average_precision_score(muestra.y, modelo.predict_proba(muestra[COLUMNAS_X])[:, 1]))
    if len(muestra) != meta["filas"] or abs(pr_auc - meta["pr_auc_muestra"]) > TOLERANCIA:
        raise ValueError("La referencia no reproduce la métrica de la muestra oficial")
    return modelo, {**meta, "pr_auc_observada": pr_auc}


def evaluar(horizonte, nombre, modelo, meta, tabla, p90, cuartiles):
    nivel = p90_objetivo(tabla, p90)
    if pd.isna(nivel).any():
        raise ValueError("El histórico no cubre todos los cantones y días objetivo")
    etiquetas = etiquetar(tabla, p90)
    probabilidades = modelo.predict_proba(tabla[COLUMNAS_X])[:, 1]
    fechas = tabla.fecha.dt.strftime("%Y-%m-%d")
    filas = [
        {"fecha": fecha, "entradas": {"cod_canton": canton, "region": region}, "target": int(y),
         "probabilidad": float(score), "decision_baseline": bool(promedio > referencia),
         "decision": ALERTA if score >= meta["umbral"] else "mantener_planificacion"}
        for fecha, canton, region, promedio, referencia, y, score in zip(
            fechas, tabla.cod_canton, tabla.region, tabla.prom_4_mismo_dia, nivel, etiquetas, probabilidades)
    ]
    curva = comparar_cupo_semanal(filas)
    resumen_general = {"horizonte": horizonte, "modelo": nombre, "run_id": meta["run_id"],
                       "umbral": meta["umbral"], "desde": str(tabla.fecha.min().date()),
                       "hasta": str(tabla.fecha.max().date()), **resumen(filas)}
    grupos = defaultdict(list)
    for f in filas:
        grupos["region", f["entradas"]["region"]].append(f)
        grupos["cuartil_volumen_historico", cuartiles[f["entradas"]["cod_canton"]]].append(f)
    segmentos = [{"horizonte": horizonte, "modelo": nombre, "dimension": dim, "grupo": grupo,
                  "cantones": len({f["entradas"]["cod_canton"] for f in segmento}), **resumen(segmento)}
                 for (dim, grupo), segmento in sorted(grupos.items())]
    return resumen_general, [{"horizonte": horizonte, "modelo": nombre, **s} for s in curva], segmentos


def comparar(snapshot, destino):
    obt = cargar(snapshot)
    comienzo = pd.Timestamp(INICIO_REPLAY)
    fin = obt.fecha.max() - pd.Timedelta(days=7)
    # Mismas fechas de decisión para los dos horizontes. Al comparar modelos en un
    # mismo horizonte comparten además exactamente las etiquetas locales.
    res, semanas, segmentos, fixtures = [], [], [], {}
    indice = None
    for h in (3, 7):
        tabla = construir_tabla_modelado(obt, h)
        train = tabla[tabla.fecha_obj < comienzo]
        test = tabla[tabla.fecha.between(comienzo, fin)]
        claves = test[["fecha", "cod_canton"]].reset_index(drop=True)
        if train.empty or test.empty or (indice is not None and not claves.equals(indice)):
            raise ValueError("Los horizontes necesitan una ventana común, madura y sin huecos")
        indice = claves
        modelo, meta = cargar_original(h)
        fixtures[str(h)] = meta
        candidatos = [("original_pset3", modelo, meta)]
        if h == 3:
            if meta["run_id"] != RUN_PSET3:
                raise ValueError("El run de t+3 difiere del registro de PSet 3")
            replica = json.loads((FIXTURES / "metrica.json").read_text(encoding="utf-8"))
            replica["umbral"] = UMBRAL_ORIGINAL
            candidatos.append(("replica_juandi", mlflow.sklearn.load_model(str(FIXTURES / "modelo")), replica))
        p90 = tabla_p90(train)
        volumen = train.groupby("cod_canton").n_emergencias.median()
        # Rangos por cantón con desempate por código. Todas las medianas se
        # calculan en entrenamiento aunque el volumen cambie durante el replay.
        rangos = volumen.rank(method="first").astype(int)
        cuartiles = (((rangos - 1) * 4 // len(volumen)) + 1).map(lambda q: f"Q{q}").to_dict()
        for nombre, candidato, datos in candidatos:
            general, detalle, grupos = evaluar(h, nombre, candidato, datos, test, p90, cuartiles)
            res.append(general)
            semanas.extend(detalle)
            segmentos.extend(grupos)
    destino.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(res).to_csv(destino / "comparacion_campeones.csv", index=False)
    pd.DataFrame(semanas).to_csv(destino / "comparacion_campeones_semanas.csv", index=False)
    pd.DataFrame(segmentos).to_csv(destino / "comparacion_campeones_subgrupos.csv", index=False)
    (destino / "comparacion_campeones.json").write_text(json.dumps({
        "sha256_obt_local_evaluacion": sha_archivo(snapshot),
        "fecha_corte_obt_local": str(obt.fecha.max().date()),
        "p90_local_con_objetivos_hasta": str((comienzo - pd.Timedelta(days=1)).date()),
        "tolerancia_muestras": TOLERANCIA, "muestras_originales": fixtures,
    }, indent=2), encoding="utf-8")
    return res


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("snapshot", type=Path)
    cli.add_argument("--destino", type=Path, default=Path("docs/evidencia"))
    args = cli.parse_args()
    for r in comparar(args.snapshot, args.destino):
        print(f"t+{r['horizonte']} {r['modelo']}: PR-AUC={r['pr_auc']:.5f} "
              f"omisión a cupo fijo={r['fn_modelo_cupo']} de {r['fn_baseline']} de la regla")


if __name__ == "__main__":
    main()
