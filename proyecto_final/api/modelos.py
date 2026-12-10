"""Gestor de modelos: resuelve el alias del registro con caché por TTL.

La `fuente(h)` devuelve `(modelo, meta)`; `meta` trae nombre, version, alias y run_id.
La fuente real consulta el alias en cada llamada (barato) y solo recarga el modelo
cuando la versión cambió, así rollback y promoción se reflejan sin reiniciar.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable

log = logging.getLogger(__name__)

META_VACIA: dict[str, Any] = {"nombre": None, "version": None, "alias": None, "run_id": None}


class GestorModelos:
    def __init__(self, fuente: Callable[[int], tuple[Any, dict]], ttl_s: float = 30,
                 reloj: Callable[[], float] = time.monotonic):
        self._fuente = fuente
        self._ttl = ttl_s
        self._reloj = reloj
        self._cache: dict[int, tuple[Any, dict, float]] = {}
        self._cache: dict[int, tuple[Any, dict, float]] = {}
        self._locks = {h: threading.Lock() for h in (3, 7)}

    def obtener(self, h: int, refrescar: bool = True) -> tuple[Any | None, dict]:
        """Modelo y meta del horizonte. Con `refrescar=False` nunca toca la fuente si ya hay caché.

        La fuente (red) se consulta sin bloquear a otros horizontes; si otro hilo ya está
        refrescando este horizonte, se sirve el valor anterior en vez de esperar.
        """
        previo = self._cache.get(h)
        if previo is not None and (not refrescar or self._reloj() - previo[2] < self._ttl):
            return previo[0], previo[1]
        lock = self._locks.setdefault(h, threading.Lock())
        if not lock.acquire(blocking=previo is None):
            return previo[0], previo[1]  # otro hilo refresca: servir lo último
        try:
            previo = self._cache.get(h)
            if previo is not None and self._reloj() - previo[2] < self._ttl:
                return previo[0], previo[1]
            try:
                modelo, meta = self._fuente(h)
            except Exception as exc:  # MLflow caído: conservar lo último que cargó
                log.warning("no se pudo resolver el modelo t+%s: %s", h, exc)
                modelo, meta = (previo[0], previo[1]) if previo else (None, dict(META_VACIA))
            self._cache[h] = (modelo, meta, self._reloj())
            return modelo, meta
        finally:
            lock.release()


class FuenteMlflow:
    """Carga `ecu911-t{h}-modelo@alias` desde MLflow, recargando solo si cambia la versión."""

    def __init__(self, alias: str = "champion"):
        self.alias = alias
        self._cargados: dict[int, tuple[str, Any]] = {}

    def __call__(self, h: int) -> tuple[Any, dict]:
        import mlflow.sklearn
        from mlflow import MlflowClient

        nombre = f"ecu911-t{h}-modelo"
        mv = MlflowClient().get_model_version_by_alias(nombre, self.alias)
        version = str(mv.version)
        actual = self._cargados.get(h)
        if actual is None or actual[0] != version:
            self._cargados[h] = (version, mlflow.sklearn.load_model(f"models:/{nombre}/{version}"))
        meta = {"nombre": nombre, "version": version, "alias": self.alias, "run_id": mv.run_id}
        return self._cargados[h][1], meta
