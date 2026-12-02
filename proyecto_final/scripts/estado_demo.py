"""Deja el sistema en el estado de la demostración y, opcionalmente, relanza un lote en Kestra.

    python scripts/estado_demo.py                          # champion = v1 en t+3 y t+7, respaldo apagado
    python scripts/estado_demo.py --relanzar L20           # además relanza produccion_lotes L20 (deriva)
    python scripts/estado_demo.py --relanzar L20 --limpiar # borra antes las predicciones de L20

Estado restaurado:
- alias `champion` de ecu911-t3-modelo y ecu911-t7-modelo en la versión original (`--version`, 1 por
  defecto: ningún challenger fue promovido en la simulación). El alias `challenger` no se toca (queda en
  el último challenger evaluado y rechazado). Espera, acotado, a que `/modelo` de la API lo refleje.
- interruptor de respaldo de la API apagado (`POST /admin/respaldo`, token ADMIN_TOKEN de .env).

Relanzar un lote (`--relanzar`): crea una ejecución de `ecu911.produccion_lotes` con ese `lote_id`
(credenciales de Kestra de .env) y no la espera; se sigue en la UI de Kestra (http://localhost:8080).
OJO: la API agrega filas a PREDICCIONES en cada envío, así que relanzar un lote ya procesado DUPLICA sus
predicciones (y sus líneas en el log de sistema, que alimentan la latencia del monitoreo).
LOTES_ENVIOS, EVALUACION, MONITOREO y ALERTAS se reemplazan por lote (no se duplican). Con `--limpiar`
se borran antes las filas del lote en PREDICCIONES y sus líneas del log de sistema; aun así, las filas
de EVALUACION de ese lote (calculadas cuando maduró) conservan los id_prediccion anteriores (mismas
probabilidades: mismo modelo v1). Para la evidencia entregada se usó la corrida original; después de
una demo en vivo, volver a ejecutar scripts/exportar_evidencia.py solo si se quiere incluirla.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "scripts"))

from demo_operacion import esperar_version, limpiar_lote_predicciones  # noqa: E402

PATRON_LOTE = re.compile(r"^L\d{2}$")
URL_KESTRA = os.getenv("URL_KESTRA", "http://localhost:8080")


def validar_lote(lote_id: str) -> str:
    """Mismo validador que el input del flow produccion_lotes (L01, L02, ...)."""
    if not PATRON_LOTE.match(lote_id or ""):
        raise ValueError(f"lote_id inválido: {lote_id!r} (formato L01, L02, ...)")
    return lote_id


def restaurar_champion(version: str) -> None:
    from mlflow import MlflowClient

    from src.experimento import configurar_mlflow
    configurar_mlflow()
    cliente = MlflowClient()
    for h in (3, 7):
        nombre = f"ecu911-t{h}-modelo"
        actual = str(cliente.get_model_version_by_alias(nombre, "champion").version)
        if actual != version:
            cliente.set_registered_model_alias(nombre, "champion", version)
        aliases = cliente.get_registered_model(nombre).aliases
        _, seg = esperar_version(h, version)
        cambio = f"v{actual} -> v{version}" if actual != version else f"ya en v{version}"
        print(f"{nombre}: champion {cambio} (aliases {dict(aliases)}; /modelo lo reporta en {seg:.0f} s)")


def apagar_respaldo() -> None:
    import requests
    token = os.environ.get("ADMIN_TOKEN")
    if not token:
        raise SystemExit("falta ADMIN_TOKEN en .env")
    url = os.getenv("URL_API", "http://localhost:8000")
    r = requests.post(f"{url}/admin/respaldo", json={"activo": False}, headers={"x-token": token}, timeout=30)
    r.raise_for_status()
    print(f"interruptor de respaldo: {r.json()}")


def limpiar_lote(lote_id: str) -> None:
    n = limpiar_lote_predicciones(lote_id)
    print(f"borradas {n} filas de PREDICCIONES y las líneas del log de sistema de {lote_id}")


def relanzar(lote_id: str) -> None:
    import requests
    auth = (os.environ["KESTRA_ADMIN_USER"], os.environ["KESTRA_ADMIN_PASSWORD"])
    r = requests.post(f"{URL_KESTRA}/api/v1/main/executions/ecu911/produccion_lotes",
                      files={"lote_id": (None, lote_id)}, auth=auth, timeout=30)
    r.raise_for_status()
    ej = r.json()["id"]
    print(f"produccion_lotes {lote_id}: ejecución {ej} -> {URL_KESTRA}/ui/main/executions/ecu911/produccion_lotes/{ej}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--version", default="1", help="versión original del champion (ambos horizontes)")
    ap.add_argument("--relanzar", metavar="LOTE", help="relanza produccion_lotes para este lote (p. ej. L20)")
    ap.add_argument("--limpiar", action="store_true", help="con --relanzar: borra antes las predicciones del lote")
    a = ap.parse_args(argv)
    if a.limpiar and not a.relanzar:
        ap.error("--limpiar solo tiene sentido con --relanzar")
    lote = validar_lote(a.relanzar) if a.relanzar else None

    from dotenv import load_dotenv
    load_dotenv(RAIZ / ".env")
    restaurar_champion(str(a.version))
    apagar_respaldo()
    if lote:
        if a.limpiar:
            limpiar_lote(lote)
        else:
            print(f"AVISO: {lote} ya fue procesado; sus predicciones quedarán duplicadas en PREDICCIONES "
                  "(usar --limpiar para evitarlo)")
        relanzar(lote)
    return 0


if __name__ == "__main__":
    sys.exit(main())
