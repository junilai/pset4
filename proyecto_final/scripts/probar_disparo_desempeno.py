"""Prueba el disparo con los umbrales vigentes en una copia de la corrida L12-L23."""
from __future__ import annotations

import json
from pathlib import Path
from time import monotonic, sleep

import mlflow
import requests
from dotenv import dotenv_values
from mlflow import MlflowClient

from scripts.cargar_lotes import _conectar
from scripts.ejecutar_lotes import esperar
from src.produccion import UMBRALES

PRUEBA = "ECU911.PRODUCCION_PRUEBA"
ORIGEN = "ECU911.PRODUCCION"
API = "http://localhost:8080/api/v1/main"
EVIDENCIA = Path("data/exportacion_L12_L23/disparo_desempeno.json")


def degradar(cur, lote: str) -> None:
    cur.execute(
        f"UPDATE {PRUEBA}.EVALUACION SET PROBABILIDAD = 1 - PROBABILIDAD, "
        "DECISION = IFF(1 - PROBABILIDAD >= %s, 'alertar', 'no_alertar') "
        "WHERE LOTE_ID = %s AND H = 3",
        (UMBRALES[3], lote),
    )
    if cur.rowcount != 1568:
        raise RuntimeError(f"{lote}: se esperaban 1.568 filas etiquetadas y se encontraron {cur.rowcount}")


def monitorear(sesion: requests.Session, lote: str) -> dict:
    r = sesion.post(f"{API}/executions/ecu911/monitoreo",
                   files={"lote_id": (None, lote), "esquema": (None, "PRODUCCION_PRUEBA")}, timeout=15)
    r.raise_for_status()
    eid = r.json()["id"]
    print(f"{lote} prueba de monitoreo {eid}", flush=True)
    return esperar(sesion, API, eid)


def main() -> None:
    env = dotenv_values(".env")
    mlflow.set_tracking_uri(env["MLFLOW_TRACKING_URI"])
    cliente = MlflowClient()
    n = "ecu911-prueba-t3-modelo"
    origen = cliente.get_model_version_by_alias("ecu911-t3-modelo", "champion")
    with _conectar() as con:
        cur = con.cursor()
        # Se exige un esquema nuevo. Los cambios siguientes afectan exclusivamente a la copia.
        cur.execute(f"CREATE SCHEMA {PRUEBA} CLONE {ORIGEN}")
        cur.execute(f"DELETE FROM {PRUEBA}.EVALUACION WHERE LOTE_ID > 'L20'")
        cur.execute(f"DELETE FROM {PRUEBA}.MONITOREO WHERE LOTE_ID >= 'L20'")
        cur.execute(f"DELETE FROM {PRUEBA}.ALERTAS WHERE LOTE_ID >= 'L20'")
        cur.execute(f"DELETE FROM {PRUEBA}.LOTES_ENVIOS WHERE LOTE_ID > 'L21'")
        degradar(cur, "L20")
    version = mlflow.register_model(f"runs:/{origen.run_id}/modelo", n)
    cliente.set_registered_model_alias(n, "champion", version.version)

    with requests.Session() as s:
        s.auth = (env["KESTRA_ADMIN_USER"], env["KESTRA_ADMIN_PASSWORD"])
        primero = monitorear(s, "L21")
        vars_primero = next(t["outputs"]["vars"] for t in primero["taskRunList"] if t["taskId"] == "monitorear")
        assert vars_primero["reentrenar_3"] in (False, "false")

        with _conectar() as con:
            cur = con.cursor()
            cur.execute(f"INSERT INTO {PRUEBA}.EVALUACION SELECT * FROM {ORIGEN}.EVALUACION WHERE LOTE_ID = 'L21'")
            cur.execute(f"INSERT INTO {PRUEBA}.LOTES_ENVIOS SELECT * FROM {ORIGEN}.LOTES_ENVIOS WHERE LOTE_ID = 'L22'")
            degradar(cur, "L21")
        segundo = monitorear(s, "L22")
        vars_segundo = next(t["outputs"]["vars"] for t in segundo["taskRunList"] if t["taskId"] == "monitorear")
        assert vars_segundo["motivo_3"].startswith("desempeno:")
        hijo = next(t["outputs"]["executionId"] for t in segundo["taskRunList"] if t["taskId"] == "lanzar_reentrenamiento_t3")
        resultado = {
            "esquema": PRUEBA,
            "modelo_prueba": n,
            "run_id_champion_origen": origen.run_id,
            "perturbacion": "1 - probabilidad de t+3 en EVALUACION, con decisión recalculada al umbral vigente",
            "lotes_alterados": ["L20", "L21"],
            "primer_monitoreo": primero["id"],
            "primer_disparo": vars_primero["reentrenar_3"],
            "segundo_monitoreo": segundo["id"],
            "motivo_disparo": vars_segundo["motivo_3"],
            "reentrenamiento": hijo,
        }
        EVIDENCIA.parent.mkdir(parents=True, exist_ok=True)
        EVIDENCIA.write_text(json.dumps(resultado, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(resultado["motivo_disparo"], flush=True)
        limite = monotonic() + 300
        while monotonic() < limite:
            r = s.get(f"{API}/executions/{hijo}", timeout=10)
            r.raise_for_status()
            ejecucion = r.json()
            estado = ejecucion["state"]["current"]
            if estado in {"FAILED", "KILLED", "SUCCESS", "WARNING"}:
                raise RuntimeError(f"El reentrenamiento de prueba terminó en {estado} antes de la pausa")
            if estado == "PAUSED":
                resultado["estado_antes_de_decidir"] = estado
                resultado["comparacion"] = next(
                    t["outputs"]["vars"] for t in ejecucion["taskRunList"] if t["taskId"] == "reentrenar_evaluar"
                )
                EVIDENCIA.write_text(json.dumps(resultado, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                return
            sleep(4)
        raise TimeoutError(f"No se observó la pausa de {hijo} en cinco minutos")


if __name__ == "__main__":
    main()
