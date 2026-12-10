"""
Simulación de producción (sección 5).

Datos posteriores a la fecha de corte del entrenamiento: el año de prueba (fechas objetivo
2025-09-01 .. 2026-08-31), en 12 lotes mensuales por mes de la fecha objetivo (t+3).

Horizonte: el lote k se predice al cierre del mes k. Su target (volumen real en t+3) termina
de llegar dentro del mes k, así que su desempeño se calcula en el paso k+1 (cuando ya se
procesa el lote siguiente), nunca al mismo tiempo que la predicción.

Deriva inducida: lote 10 (junio 2026). Todas las features de conteo (n_emergencias, lags,
medias) llegan multiplicadas por 0,5, como si una falla en la integración de la fuente
registrara la mitad de las llamadas de los días previos. El target (obj_n_emergencias_t3) NO
se altera: la demanda real no cambió, cambió lo que ve el modelo.

Uso:
  python -m src.simulacion preparar [--reiniciar]   crea ML.LOTES_SIMULACION y ML.UMBRALES_P90
  python -m src.simulacion puntuar --lote 3         envía el lote 3 a la API (/predecir_lote)
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from src import snowflake_io as sf
from src.datos import _cargar_env, cargar_obt, construir_dataset, dividir_train_test, umbrales_p90
from src.pipeline import CONTEOS, ENTRADA

N_LOTES = 12
LOTE_CON_DERIVA = 10
FACTOR_DERIVA = 0.5


def salida_kestra(**valores) -> None:
    """Outputs para Kestra (sintaxis ::{"outputs": ...}:: de los script tasks)."""
    print("::" + json.dumps({"outputs": valores}, default=str) + "::")


def inducir_deriva(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    sel = df["lote"] == LOTE_CON_DERIVA
    for c in CONTEOS:
        nuevo = df[c] * FACTOR_DERIVA
        if df[c].dtype.kind == "i":
            nuevo = nuevo.round()
        df[c] = np.where(sel, nuevo, df[c]).astype(df[c].dtype)
    df["con_deriva"] = sel
    return df


def preparar(reiniciar: bool = False) -> None:
    obt, meta = cargar_obt()
    train, test = dividir_train_test(construir_dataset(obt))
    periodos = sorted(test["periodo_obj"].unique())
    assert len(periodos) == N_LOTES, periodos
    test = test.assign(lote=test["periodo_obj"].map({p: i for i, p in enumerate(periodos, 1)}),
                       periodo=test["periodo_obj"])
    lotes = inducir_deriva(test)[["lote", "periodo", "cod_canton", "fecha", "fecha_obj"] + ENTRADA[1:]
                                 + ["obj_n_emergencias_t3", "con_deriva"]]
    lotes["fecha"] = lotes["fecha"].dt.date
    lotes["fecha_obj"] = lotes["fecha_obj"].dt.date
    u = umbrales_p90(train).reset_index()
    con = sf.conectar()
    try:
        sf.crear_tablas(con)
        if reiniciar:      # simulación desde cero: vacía lo que produce la operación
            for t in ("PREDICCIONES", "SOLICITUDES", "MONITOREO", "ALERTAS"):
                sf.ejecutar(f"TRUNCATE TABLE IF EXISTS {sf.ESQUEMA}.{t}", con)
        sf.escribir(lotes, "LOTES_SIMULACION", con, sobrescribir=True)
        sf.escribir(u, "UMBRALES_P90", con, sobrescribir=True)
    finally:
        con.close()
    resumen = lotes.groupby(["lote", "periodo"]).agg(filas=("cod_canton", "size"), deriva=("con_deriva", "max"))
    print(resumen.to_string())
    print(f"Lotes listos en ML.LOTES_SIMULACION ({len(lotes):,} filas). Fuente: {meta['tabla_origen']} "
          f"hash {meta['dataset_hash'][:12]}. Target fijo: P90 del entrenamiento ({len(u)} cantón-día).")


def _registros(g: pd.DataFrame) -> list[dict]:
    cols = ["cod_canton", "fecha"] + ENTRADA[1:]
    x = g[cols].copy()
    x["fecha"] = pd.to_datetime(x["fecha"]).dt.strftime("%Y-%m-%d")
    for c in ("es_feriado", "es_feriado_t3", "es_fin_de_semana_obj"):
        x[c] = x[c].astype(bool)
    for c in ("dia_semana", "dia_semana_obj", "mes_obj", "n_emergencias"):
        x[c] = x[c].astype(int)
    x = x.astype(object).where(pd.notna(x), None)
    return x.to_dict(orient="records")


def puntuar(lote: int, api_url: str, token: str) -> dict:
    """Envía el lote a la API, un request por día (224 cantones), como el batch diario."""
    import httpx
    df = sf.leer(f"SELECT * FROM {sf.ESQUEMA}.LOTES_SIMULACION WHERE LOTE = {int(lote)} ORDER BY FECHA, COD_CANTON")
    if df.empty:
        raise SystemExit(f"El lote {lote} no existe en ML.LOTES_SIMULACION (correr 'preparar').")
    sf.ejecutar(f"DELETE FROM {sf.ESQUEMA}.PREDICCIONES WHERE LOTE = {int(lote)}")      # idempotente
    sf.ejecutar(f"DELETE FROM {sf.ESQUEMA}.SOLICITUDES WHERE LOTE = {int(lote)}")
    codigos, latencias, versiones = [], [], set()
    with httpx.Client(base_url=api_url, timeout=60) as cli:
        info = cli.get("/modelo").json()
        for fecha, g in df.groupby("fecha"):
            t0 = time.perf_counter()
            r = cli.post(f"/predecir_lote?lote={int(lote)}", json={"registros": _registros(g)})
            latencias.append((time.perf_counter() - t0) * 1000)
            codigos.append(r.status_code)
            if r.status_code == 200:
                versiones.update(str(p["version_modelo"]) for p in r.json()["predicciones"])
        cli.post("/admin/vaciar", headers={"X-Admin-Token": token}).raise_for_status()
    codigos = np.array(codigos)
    resumen = {"lote": int(lote), "periodo": str(df["periodo"].iloc[0]), "filas": len(df),
               "solicitudes": len(codigos), "ok": int((codigos == 200).sum()),
               "errores_4xx": int(((codigos >= 400) & (codigos < 500)).sum()),
               "errores_5xx": int((codigos >= 500).sum()),
               "latencia_p50_ms": float(np.percentile(latencias, 50)),
               "latencia_p95_ms": float(np.percentile(latencias, 95)),
               "versiones_modelo": sorted(versiones), "modelo_en_uso": info.get("version")}
    print(json.dumps(resumen, indent=1))
    salida_kestra(**resumen)
    return resumen


def main():
    _cargar_env()
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("preparar")
    p.add_argument("--reiniciar", action="store_true")
    q = sub.add_parser("puntuar")
    q.add_argument("--lote", type=int, required=True)
    a = ap.parse_args()
    if a.cmd == "preparar":
        preparar(a.reiniciar)
    else:
        puntuar(a.lote, os.environ.get("API_URL", "http://localhost:8000"), os.environ.get("ADMIN_TOKEN", ""))


if __name__ == "__main__":
    main()
