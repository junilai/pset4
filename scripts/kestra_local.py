"""Ejecuta el replay en la instancia local de Kestra y conserva evidencia verificable."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

from dotenv import load_dotenv
import httpx

API = "http://127.0.0.1:8080/api/v1/main"
FIN = {"SUCCESS", "FAILED", "KILLED", "CANCELLED", "WARNING"}


def esperar(client, id_ejecucion, estados, minutos=10):
    inicio = time.monotonic()
    ultimo = ""
    while time.monotonic() - inicio < minutos * 60:
        r = client.get(f"/executions/{id_ejecucion}")
        r.raise_for_status()
        datos = r.json()
        actual = datos["state"]["current"]
        if actual != ultimo:
            print(id_ejecucion, datos["flowId"], actual, flush=True)
            ultimo = actual
        if actual in estados:
            return datos
        time.sleep(2)
    raise TimeoutError(id_ejecucion)


def resumen(e):
    return {"id": e["id"], "flowId": e["flowId"], "state": e["state"]["current"],
            "historial": e["state"]["histories"],
            "tareas": [{"taskId": t["taskId"], "state": t["state"]["current"]}
                       for t in e.get("taskRunList", [])]}


def ejecutar(client, flujo, inputs):
    r = client.post(f"/executions/ecu911/{flujo}",
                    files={key: (None, str(value)) for key, value in inputs.items()})
    r.raise_for_status()
    datos = r.json()
    print(flujo, datos["id"], flush=True)
    return datos["id"]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("accion", choices=["lotes", "pausa", "verificar", "estres"])
    cli.add_argument("--id")
    cli.add_argument("--env", type=Path, default=Path(".env"))
    args = cli.parse_args()
    load_dotenv(args.env)
    with httpx.Client(base_url=API, timeout=20, auth=(os.environ["KESTRA_ADMIN_USER"],
                                                     os.environ["KESTRA_ADMIN_PASSWORD"])) as c:
        if args.accion == "lotes":
            e = esperar(c, ejecutar(c, "produccion_lotes", {"incluir_inducido": "true"}), FIN)
            nombre = "lotes"
        elif args.accion == "pausa":
            e = esperar(c, ejecutar(c, "reentrenamiento", {"lote": "L09", "motivo": "investigacion_replay"}),
                        FIN | {"PAUSED"})
            nombre = "pausa"
        elif args.accion == "estres":
            if os.getenv("OPS_SCENARIO") != "estres" or os.getenv("OPS_SOURCE", "local") != "local":
                cli.error("usa la configuración de un entorno local aislado para el estrés")
            e = esperar(c, ejecutar(c, "produccion_estres", {}), FIN)
            nombre = "lotes_estres"
        else:
            if not args.id:
                cli.error("--id es obligatorio para verificar")
            e = esperar(c, args.id, FIN | {"PAUSED"})
            nombre = "decision"
    destino = Path("docs/evidencia")
    destino.mkdir(exist_ok=True, parents=True)
    datos = {"comprobado_en": datetime.now(timezone.utc).isoformat(), **resumen(e)}
    (destino/f"kestra_{nombre}.json").write_text(json.dumps(datos, indent=2), encoding="utf-8")
    if e["state"]["current"] not in {"SUCCESS", "PAUSED"}:
        raise SystemExit("Revisar el paso fallido en Kestra.")


if __name__ == "__main__":
    main()
