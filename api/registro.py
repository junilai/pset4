"""
Registro de predicciones y solicitudes.

Las filas se encolan en memoria y un hilo las escribe en lotes cada REGISTRO_INTERVALO_SEG
segundos en Snowflake (ML.PREDICCIONES y ML.SOLICITUDES). Así la escritura no suma latencia
a la respuesta. Si Snowflake no está configurado (CI) o falla, las filas van a CSV en
REGISTRO_DIR para no perder la trazabilidad.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path

import pandas as pd

from src import snowflake_io

log = logging.getLogger("api.registro")


class Registro:
    def __init__(self):
        self.intervalo = float(os.environ.get("REGISTRO_INTERVALO_SEG", "2"))
        self.dir = Path(os.environ.get("REGISTRO_DIR", "/tmp/registro_api"))
        destino = os.environ.get("REGISTRO_DESTINO", "auto")
        self.usa_snowflake = destino == "snowflake" or (destino == "auto" and snowflake_io.configurado())
        self._colas: dict[str, list[dict]] = {"PREDICCIONES": [], "SOLICITUDES": []}
        self._lock = threading.Lock()
        self._escritura = threading.Lock()
        self._con = None
        self._hilo: threading.Thread | None = None
        self._parar = threading.Event()

    @property
    def destino(self) -> str:
        return "snowflake" if self.usa_snowflake else f"csv:{self.dir}"

    @property
    def pendientes(self) -> int:
        with self._lock:
            return sum(len(c) for c in self._colas.values())

    def agregar(self, tabla: str, filas: list[dict]) -> None:
        with self._lock:
            self._colas[tabla].extend(filas)

    # ------------------------------------------------------------ escritura
    def _csv(self, tabla: str, df: pd.DataFrame) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        ruta = self.dir / f"{tabla.lower()}.csv"
        df.to_csv(ruta, mode="a", header=not ruta.exists(), index=False)

    def vaciar(self) -> None:
        with self._escritura:                      # un solo escritor a la vez (hilo o /admin/vaciar)
            with self._lock:
                lotes = {t: c for t, c in self._colas.items() if c}
                self._colas = {t: [] for t in self._colas}
            self._escribir(lotes)

    def _escribir(self, lotes: dict) -> None:
        for tabla, filas in lotes.items():
            df = pd.DataFrame(filas)
            if self.usa_snowflake:
                try:
                    if self._con is None:
                        self._con = snowflake_io.conectar()
                        snowflake_io.crear_tablas(self._con)
                    snowflake_io.escribir(df, tabla, con=self._con)
                    continue
                except Exception as e:
                    log.error("No se pudo escribir %s en Snowflake (%s); se guarda en CSV", tabla, e)
                    self._con = None
            self._csv(tabla, df)

    def _bucle(self) -> None:
        while not self._parar.is_set():
            time.sleep(self.intervalo)
            try:
                self.vaciar()
            except Exception:
                log.exception("Error vaciando el registro")

    def iniciar(self) -> None:
        self._hilo = threading.Thread(target=self._bucle, daemon=True, name="registro")
        self._hilo.start()

    def detener(self) -> None:
        self._parar.set()
        self.vaciar()
        if self._con is not None:
            self._con.close()
