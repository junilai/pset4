"""Demostración local del mismo motor que invoca Kestra y exportación auditable."""
import argparse
from datetime import date, timedelta
import json
import os
from pathlib import Path

from dotenv import load_dotenv
import mlflow
import pandas as pd

from api.registro import Registro
from src.almacen import Almacen
from src.politica import EXPERIMENTO, MODELO
from src.reentrenar import Reentrenamiento
from src.metricas_operativas import comparar_cupo_semanal
from src.simulacion import Simulacion, plan_estres, plan_replay


def exportar(db, uri, out, snowflake=False):
    out.mkdir(parents=True, exist_ok=True)
    tipos = ("predicciones", "monitoreo", "alertas", "reentrenamientos", "control")
    if snowflake:
        from src.snow import descargar_evidencia
        tablas = descargar_evidencia()
    else:
        tablas = ((tipo, db.leer(tipo)) for tipo in tipos)
    lotes = {}
    predicciones = []
    for tabla, filas in tablas:
        if tabla == "monitoreo":
            lotes = {f["lote"]: f for f in filas if f["maduro"]}
        elif tabla == "predicciones":
            predicciones = filas
        df = pd.json_normalize(filas, max_level=1 if tabla == "monitoreo" else 0)
        for col in df.columns:
            if not df.empty and isinstance(next((x for x in df[col] if isinstance(x, (list, dict))), None), (list, dict)):
                df[col] = df[col].map(lambda x: json.dumps(x, ensure_ascii=False, sort_keys=True)
                                     if isinstance(x, (list, dict)) else x)
        df.to_csv(out / f"{tabla}.csv", index=False)
    if lotes and predicciones:
        semanas = []
        for inducida in (False, True):
            filas = [f for f in predicciones if f.get("lote") in lotes and f.get("target") is not None
                     and lotes[f["lote"]]["inducido"] == inducida]
            escenario = "inducido" if inducida else "natural"
            semanas.extend({"escenario": escenario, **s} for s in comparar_cupo_semanal(filas))
        if semanas:
            pd.DataFrame(semanas).to_csv(out / "presupuesto_semanal.csv", index=False)
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    if exp := mlflow.get_experiment_by_name(EXPERIMENTO):
        runs = mlflow.search_runs([exp.experiment_id], max_results=5000)
        runs.to_csv(out / "corridas_operacion.csv", index=False)
        runs.loc[runs["tags.fase"] == "reentrenamiento"].to_csv(out / "corridas_reentrenamiento.csv", index=False)
        base = out / "corridas_pset3.csv"
        if base.is_file():
            runs = pd.concat([pd.read_csv(base), runs], ignore_index=True).drop_duplicates("run_id")
        runs.to_csv(out / "corridas.csv", index=False)


def replay(sim, entrenar=False, estres=False):
    plan = list(plan_estres() if estres else plan_replay())
    if estres and any(r["lote"] not in {"E01", "E02"} for r in sim.db.leer("control") if "lote" in r):
        raise ValueError("Usa una base operativa separada para el escenario de estrés")
    for lote, inicio, fin, inducir in plan:
        sim.producir(lote, inicio, fin, inducir)
        pendiente = sim.monitorear(lote, fin)
        if not pendiente["maduro"]:
            assert pendiente["desempeno"]["evaluadas"] == 0
        maduro = sim.monitorear(lote, fin + timedelta(days=3))
        print(lote, maduro["filas"], maduro["maduro"], maduro["diagnostico"],
              f"reentrenar={maduro['disparar_reentreno']}", flush=True)
    if entrenar:
        re = Reentrenamiento(sim)
        candidato = re.preparar(plan[-1][0], "desempeno" if estres else "investigacion_replay")
        print(json.dumps(candidato, ensure_ascii=False, indent=2), flush=True)
        if not estres and not candidato["regla"]["apto"]:
            decision = re.decidir(candidato["id"], False, "No supera la regla de promoción", "validación local")
            print(json.dumps({"decision": decision["estado"], "version": sim.registro.actual().version}))
        return candidato
    return None


def main():
    load_dotenv()
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("accion", choices=["local", "estres", "exportar"])
    cli.add_argument("--reentrenar", action="store_true")
    cli.add_argument("--snowflake", action="store_true", help="Exporta desde las tablas operativas de Snowflake")
    cli.add_argument("--docs", type=Path, default=Path("docs"))
    args = cli.parse_args()
    db = Almacen(os.getenv("OPS_DB", "runtime/operacion.sqlite"))
    registro = Registro(os.environ["MLFLOW_TRACKING_URI"], intervalo=0)
    if args.accion in {"local", "estres"}:
        p = json.loads(Path(os.getenv("PERFIL_PATH", "data/perfil.json")).read_text(encoding="utf-8"))
        sim = Simulacion(db, registro, p, "local", os.environ["OBT_PATH"])
        replay(sim, args.reentrenar, estres=args.accion == "estres")
    exportar(db, registro.uri, args.docs, snowflake=args.snowflake)


if __name__ == "__main__":
    main()
