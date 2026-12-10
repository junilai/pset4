"""Demostraciones manuales de operación de la API (evidencia para el video y el memo).

    python scripts/demo_operacion.py rollback --h 3 --version 6   # mueve champion a v6 y lo regresa
    python scripts/demo_operacion.py respaldo                     # interruptor de respaldo on -> off

Ambas guardan las respuestas JSON con marca de tiempo en docs/evidencia/.

- `rollback`: NO es una decisión de promoción. Mueve el alias `champion` con el cliente de MLflow
  (no usa `src.reentrenar.promover`, que escribiría una fila `promovido` en REENTRENAMIENTOS y
  sobrescribiría el tag `decision` de la versión). La versión previa queda anotada en el tag
  `demo_rollback_champion_previo` de la versión usada. Espera (acotado) a que `/modelo` refleje el
  cambio por la caché de ~30 s de la API, sin reiniciarla, y al final devuelve `champion` a la versión
  previa (rollback). El alias `challenger` no se toca.
- `respaldo`: `POST /admin/respaldo` (token ADMIN_TOKEN de .env, nunca se imprime) encendido -> una
  predicción con `lote_id` DEMO_RESPALDO (`respaldo: true`, regla de negocio) -> apagado -> una
  predicción con el modelo. Después borra esas filas de ECU911.PRODUCCION.PREDICCIONES y sus líneas
  del log de sistema de la API para no contaminar la evidencia de los lotes.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

EVIDENCIA = RAIZ / "docs" / "evidencia"
LOG_SISTEMA = RAIZ / "api" / "logs" / "solicitudes.jsonl"
LOTE_DEMO = "DEMO_RESPALDO"
NOTA_ROLLBACK = ("Demostración manual de rollback (no es una decisión de promoción): se mueve el alias "
                 "champion a una versión challenger ya rechazada y se regresa a la versión previa.")
NOTA_RESPALDO = ("Demostración manual del interruptor de respaldo; las filas DEMO_RESPALDO se borraron "
                 "de PREDICCIONES después de la demostración.")
# Observación válida fija (mismos valores que tests/test_contrato.py).
OBSERVACION = {
    "cod_canton": "0101", "dia_semana": 3, "n_emergencias": 40,
    "n_seguridad_ciudadana": 10, "n_gestion_sanitaria": 5, "n_transito_movilidad": 5,
    "n_servicios_municipales": 5, "n_gestion_siniestros": 5, "n_servicio_militar": 0,
    "n_gestion_riesgos": 5, "n_sin_servicio": 5,
    "lag_1d": 38, "lag_7d": 41, "lag_14d": 39, "lag_28d": 40,
    "media_prev_7d": 40.5, "media_prev_28d": 39.2, "prom_4_mismo_dia": 40.0,
    "tendencia_7_28": 1.03, "dow_obj": 6, "mes_obj": 5,
    "es_feriado_obj": 0, "es_feriado": 0, "region": "Sierra",
}


# ---------------------------------------------------------------------------
# Lógica pura (con pruebas)
# ---------------------------------------------------------------------------
def envolver(paso: str, respuesta: dict, nota: str, ts: str | None = None, **extra) -> dict:
    """Registro de evidencia: paso, marca de tiempo UTC, nota y la respuesta tal cual."""
    return {"paso": paso, "ts": ts or datetime.now(timezone.utc).isoformat(), "nota": nota, **extra,
            "respuesta": respuesta}


def version_en_modelo(respuesta_modelo: dict, h: int) -> str | None:
    """Versión que `/modelo` reporta para el horizonte h."""
    return (respuesta_modelo.get(str(h)) or {}).get("version")


def lineas_sin_lote(lineas: list[str], lote_id: str) -> list[str]:
    """Quita del log de sistema las líneas del lote dado (las demás, incluidas las ilegibles, quedan)."""
    salida = []
    for linea in lineas:
        try:
            if json.loads(linea).get("lote_id") == lote_id:
                continue
        except (ValueError, AttributeError):
            pass
        salida.append(linea)
    return salida


# ---------------------------------------------------------------------------
# E/S
# ---------------------------------------------------------------------------
def _url() -> str:
    return os.getenv("URL_API", "http://localhost:8000")


def _guardar(nombre: str, registro: dict) -> Path:
    EVIDENCIA.mkdir(parents=True, exist_ok=True)
    ruta = EVIDENCIA / nombre
    ruta.write_text(json.dumps(registro, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"  -> {ruta.relative_to(RAIZ)}")
    return ruta


def _get_modelo() -> dict:
    import requests
    r = requests.get(f"{_url()}/modelo", timeout=60)
    r.raise_for_status()
    return r.json()


def esperar_version(h: int, version: str, limite_s: float = 90, cada_s: float = 5) -> tuple[dict, float]:
    """Consulta `/modelo` hasta que reporte `version` para h (acotado). Devuelve (respuesta, segundos)."""
    t0 = time.monotonic()
    while True:
        resp = _get_modelo()
        if version_en_modelo(resp, h) == str(version):
            return resp, time.monotonic() - t0
        if time.monotonic() - t0 > limite_s:
            raise TimeoutError(f"/modelo no reflejó la versión {version} de t+{h} en {limite_s} s")
        time.sleep(cada_s)


def demo_rollback(h: int, version: str) -> None:
    from mlflow import MlflowClient

    from src.experimento import configurar_mlflow
    configurar_mlflow()
    cliente = MlflowClient()
    nombre = f"ecu911-t{h}-modelo"
    previa = str(cliente.get_model_version_by_alias(nombre, "champion").version)
    if previa == str(version):
        raise SystemExit(f"champion de {nombre} ya está en v{version}; nada que demostrar")
    challenger = cliente.get_registered_model(nombre).aliases.get("challenger")
    print(f"{nombre}: champion v{previa}, challenger v{challenger}; demo -> v{version} -> v{previa}")

    antes = _get_modelo()
    _guardar(f"rollback_t{h}_1_antes.json", envolver("antes", antes, NOTA_ROLLBACK, modelo=nombre))

    cliente.set_registered_model_alias(nombre, "champion", str(version))
    cliente.set_model_version_tag(nombre, str(version), "demo_rollback_champion_previo", previa)
    t_mov = datetime.now(timezone.utc).isoformat()
    durante, seg = esperar_version(h, str(version))
    print(f"  /modelo reflejó v{version} en {seg:.0f} s (sin reiniciar la API)")
    _guardar(f"rollback_t{h}_2_promovido.json",
             envolver("champion movido a la versión de demostración", durante, NOTA_ROLLBACK, modelo=nombre,
                      alias_movido_ts=t_mov, segundos_hasta_reflejar=round(seg, 1),
                      version_previa=previa, version_demo=str(version)))

    cliente.set_registered_model_alias(nombre, "champion", previa)  # rollback
    t_rb = datetime.now(timezone.utc).isoformat()
    despues, seg = esperar_version(h, previa)
    print(f"  rollback: /modelo volvió a v{previa} en {seg:.0f} s")
    aliases = cliente.get_registered_model(nombre).aliases
    _guardar(f"rollback_t{h}_3_despues.json",
             envolver("rollback a la versión previa", despues, NOTA_ROLLBACK, modelo=nombre,
                      alias_movido_ts=t_rb, segundos_hasta_reflejar=round(seg, 1),
                      aliases_registro=dict(aliases)))


def _predecir(lote_id: str) -> dict:
    import requests
    r = requests.post(f"{_url()}/predecir", json={"horizonte": 3, "lote_id": lote_id,
                                                   "observaciones": [OBSERVACION]}, timeout=120)
    r.raise_for_status()
    return r.json()


def _interruptor(activo: bool) -> dict:
    import requests
    token = os.environ.get("ADMIN_TOKEN")
    if not token:
        raise SystemExit("falta ADMIN_TOKEN en .env")
    r = requests.post(f"{_url()}/admin/respaldo", json={"activo": activo}, headers={"x-token": token}, timeout=30)
    r.raise_for_status()
    return r.json()


def limpiar_lote_predicciones(lote_id: str) -> int:
    from src.simulacion import IOSnowflake
    io = IOSnowflake()
    n = int(io.consultar("SELECT COUNT(*) AS N FROM ECU911.PRODUCCION.PREDICCIONES WHERE LOTE_ID = %s",
                         (lote_id,))["n"].iloc[0])
    io._ejecutar("DELETE FROM ECU911.PRODUCCION.PREDICCIONES WHERE LOTE_ID = %s", (lote_id,))
    if LOG_SISTEMA.exists():
        lineas = LOG_SISTEMA.read_text(encoding="utf-8").splitlines(keepends=True)
        LOG_SISTEMA.write_text("".join(lineas_sin_lote(lineas, lote_id)), encoding="utf-8")
    return n


def demo_respaldo() -> None:
    from dotenv import load_dotenv
    load_dotenv(RAIZ / ".env")
    _guardar("respaldo_1_encendido.json", envolver("POST /admin/respaldo activo=true", _interruptor(True),
                                                   NOTA_RESPALDO))
    try:
        p = _predecir(LOTE_DEMO)
        assert p["predicciones"][0]["respaldo"] is True, "con el interruptor encendido debe responder la regla"
        _guardar("respaldo_2_prediccion_regla.json", envolver("predicción con respaldo", p, NOTA_RESPALDO))
    finally:
        apagado = _interruptor(False)
    _guardar("respaldo_3_apagado.json", envolver("POST /admin/respaldo activo=false", apagado, NOTA_RESPALDO))
    p = _predecir(LOTE_DEMO)
    assert p["predicciones"][0]["respaldo"] is False, "con el interruptor apagado debe responder el modelo"
    _guardar("respaldo_4_prediccion_modelo.json", envolver("predicción con el modelo", p, NOTA_RESPALDO))
    n = limpiar_lote_predicciones(LOTE_DEMO)
    print(f"  borradas {n} filas {LOTE_DEMO} de PREDICCIONES y sus líneas del log de sistema")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rollback")
    r.add_argument("--h", type=int, choices=(3, 7), default=3)
    r.add_argument("--version", required=True, help="versión a la que se mueve champion durante la demo")
    sub.add_parser("respaldo")
    a = ap.parse_args(argv)
    if a.cmd == "rollback":
        demo_rollback(a.h, a.version)
    else:
        demo_respaldo()
    return 0


if __name__ == "__main__":
    sys.exit(main())
