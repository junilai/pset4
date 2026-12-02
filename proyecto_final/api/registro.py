"""Registro de predicciones (Snowflake con respaldo local) y log de sistema por solicitud."""
from __future__ import annotations

import json
import logging
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Protocol

log = logging.getLogger(__name__)

RAIZ_API = Path(__file__).resolve().parent
RUTA_PREDICCIONES = RAIZ_API / "logs" / "predicciones_respaldo.jsonl"
RUTA_SISTEMA = RAIZ_API / "logs" / "solicitudes.jsonl"
TABLA = "ECU911.PRODUCCION.PREDICCIONES"
COLUMNAS = ["id_prediccion", "ts", "lote_id", "horizonte", "entradas", "probabilidad", "decision",
            "respaldo", "nombre_modelo", "version_modelo", "run_id", "latencia_ms", "status"]
# Idempotente: la API crea la tabla en su primer registro si aún no existe (mismos tipos que la tabla
# usada en la simulación). El esquema ECU911.PRODUCCION lo crea scripts/cargar_lotes.py.
DDL = (f"CREATE TABLE IF NOT EXISTS {TABLA} ("
       "ID_PREDICCION VARCHAR, TS TIMESTAMP_TZ, LOTE_ID VARCHAR, HORIZONTE NUMBER(2,0), "
       "ENTRADAS VARIANT, PROBABILIDAD FLOAT, DECISION VARCHAR, RESPALDO BOOLEAN, "
       "NOMBRE_MODELO VARCHAR, VERSION_MODELO VARCHAR, RUN_ID VARCHAR, LATENCIA_MS FLOAT, "
       "STATUS NUMBER(4,0))")

_lock = threading.Lock()


def _anexar(ruta: Path, objetos: list[dict]) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with _lock, open(ruta, "a", encoding="utf-8") as f:
        for o in objetos:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")


class Registro(Protocol):
    def guardar(self, filas: list[dict]) -> None: ...


class RegistroArchivo:
    """JSON lines local (también es el respaldo de Snowflake)."""

    def __init__(self, ruta: Path | str = RUTA_PREDICCIONES):
        self.ruta = Path(ruta)

    def guardar(self, filas: list[dict]) -> None:
        _anexar(self.ruta, filas)


def conexion_snowflake_desde_env():
    import snowflake.connector

    return snowflake.connector.connect(
        account=os.environ["SNOWFLAKE_ACCOUNT"], user=os.environ["SNOWFLAKE_USER"],
        password=os.environ["SNOWFLAKE_PASSWORD"], role=os.getenv("SNOWFLAKE_ROLE"),
        warehouse=os.getenv("SNOWFLAKE_WAREHOUSE"), database=os.getenv("SNOWFLAKE_DATABASE", "ECU911"),
    )


class RegistroSnowflake:
    def __init__(self, conexion: Callable[[], object] = conexion_snowflake_desde_env,
                 respaldo: Registro | None = None):
        self._conexion = conexion
        self._respaldo = respaldo or RegistroArchivo()
        self._tabla_lista = False

    def guardar(self, filas: list[dict]) -> None:
        try:
            con = self._conexion()
            try:
                if not self._tabla_lista:
                    con.cursor().execute(DDL)
                    self._tabla_lista = True
                cols = ", ".join(c.upper() for c in COLUMNAS)
                # executemany reescribe a multi-fila solo si hay una cláusula VALUES (...);
                # VALUES no admite PARSE_JSON, por eso se aplica en el SELECT.
                sel = ", ".join(f"PARSE_JSON(column{i})" if c == "entradas" else f"column{i}"
                                for i, c in enumerate(COLUMNAS, 1))
                marcas = ", ".join(["%s"] * len(COLUMNAS))
                con.cursor().executemany(
                    f"INSERT INTO {TABLA} ({cols}) SELECT {sel} FROM VALUES ({marcas})",
                    [tuple(f[c] for c in COLUMNAS) for f in filas])
            finally:
                con.close()
        except Exception as exc:
            log.warning("Snowflake no disponible (%s); escribiendo en archivo local", exc)
            self._respaldo.guardar(filas)


def registrar_solicitud(status: int, latencia_ms: float, n: int, ruta: Path | str | None = None,
                        lote_id: str | None = None, horizonte: int | None = None) -> None:
    """Una línea por solicitud (incluye 4xx/5xx) para las métricas de sistema.
    `lote_id`/`horizonte` permiten agrupar por lote (None si la solicitud no los trae)."""
    _anexar(Path(ruta or RUTA_SISTEMA), [{
        "ts": datetime.now(timezone.utc).isoformat(), "status": status,
        "latencia_ms": round(latencia_ms, 3), "n": n, "lote_id": lote_id, "horizonte": horizonte}])


def leer_solicitudes(lote_id: str, ruta: Path | str | None = None) -> list[dict]:
    """Líneas del log de sistema de un lote (lo consume el flow `monitoreo` vía GET /sistema/{lote})."""
    ruta = Path(ruta or RUTA_SISTEMA)
    if not ruta.exists():
        return []
    salida = []
    with open(ruta, encoding="utf-8") as f:
        for linea in f:
            try:
                fila = json.loads(linea)
            except ValueError:
                continue
            if fila.get("lote_id") == lote_id:
                salida.append(fila)
    return salida


def registro_desde_env() -> Registro:
    if os.getenv("REGISTRO", "archivo").lower() == "snowflake":
        return RegistroSnowflake()
    return RegistroArchivo()
