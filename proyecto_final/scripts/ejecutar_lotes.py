"""Ejecuta un intervalo de lotes y espera a su monitoreo antes de avanzar."""
from __future__ import annotations

import argparse
from datetime import timedelta
from pathlib import Path
from time import monotonic, sleep

import requests
from dotenv import dotenv_values


def esperar(sesion: requests.Session, api: str, ejecucion: str) -> dict:
    limite = monotonic() + timedelta(minutes=15).total_seconds()
    while monotonic() < limite:
        respuesta = sesion.get(f"{api}/executions/{ejecucion}", timeout=15)
        respuesta.raise_for_status()
        datos = respuesta.json()
        estado = datos["state"]["current"]
        if estado in {"SUCCESS", "WARNING"}:
            return datos
        if estado in {"FAILED", "KILLED", "CANCELLED", "PAUSED"}:
            raise RuntimeError(f"Ejecución {ejecucion}: {estado}")
        sleep(3)
    raise TimeoutError(f"Ejecución {ejecucion}: excedió 15 minutos")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--desde", type=int, default=1)
    parser.add_argument("--hasta", type=int, required=True)
    parser.add_argument("--url", default="http://localhost:8080")
    args = parser.parse_args()
    if not 1 <= args.desde <= args.hasta <= 99:
        parser.error("El intervalo debe estar entre 1 y 99")
    env = dotenv_values(Path(__file__).resolve().parents[1] / ".env")
    api = f"{args.url.rstrip('/')}/api/v1/main"
    with requests.Session() as sesion:
        sesion.auth = (env["KESTRA_ADMIN_USER"], env["KESTRA_ADMIN_PASSWORD"])
        for numero in range(args.desde, args.hasta + 1):
            lote = f"L{numero:02d}"
            respuesta = sesion.post(f"{api}/executions/ecu911/produccion_lotes",
                                    files={"lote_id": (None, lote)}, timeout=20)
            respuesta.raise_for_status()
            ejecucion = respuesta.json()["id"]
            print(f"{lote} producción {ejecucion}", flush=True)
            produccion = esperar(sesion, api, ejecucion)
            monitoreo = next(tarea["outputs"]["executionId"] for tarea in produccion["taskRunList"]
                             if tarea["taskId"] == "monitoreo")
            estado = esperar(sesion, api, monitoreo)["state"]["current"]
            print(f"{lote} monitoreo {monitoreo} {estado}", flush=True)


if __name__ == "__main__":
    main()
