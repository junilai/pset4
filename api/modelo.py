"""
Gestor del modelo en uso.

- Fuente: MODELO_URI (por defecto models:/ecu911-modelo@champion en el servidor de MLflow).
  Cada MODELO_TTL_SEG segundos consulta a qué versión apunta el alias y, si cambió (promoción
  o rollback), carga la nueva versión. No hace falta reconstruir ni reiniciar la imagen.
  También acepta una ruta local exportada con mlflow.sklearn.save_model (CI, tests/fixtures/).
- Respaldo: si el modelo no carga, si falla al predecir o si se activa el interruptor
  (MODO_RESPALDO=true o POST /admin/respaldo), responde con la regla estacional del PSet 1
  (línea base de negocio del PSet 3) e indica respaldo=true en la respuesta.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger("api.modelo")
RECURSOS = Path(__file__).resolve().parent / "recursos"


class ReglaRespaldo:
    """Regla estacional: alerta si la media de los 4 mismos días previos supera el P90
    del cantón para el día de la semana de t+3. Probabilidad = m / (m + p90) (> 0,5 = alerta)."""
    umbral = 0.5

    def __init__(self, ruta: Path = RECURSOS / "umbrales_p90.csv"):
        u = pd.read_csv(ruta, dtype={"cod_canton": str})
        self.p90 = {(r.cod_canton, int(r.dia_semana)): float(r.umbral_p90) for r in u.itertuples()}
        self.p90_global = float(u["umbral_p90"].median())

    def predecir(self, X: pd.DataFrame) -> np.ndarray:
        p90 = np.array([self.p90.get((c, int(d)), self.p90_global)
                        for c, d in zip(X["cod_canton"], X["dia_semana_obj"])])
        m = pd.to_numeric(X["media_mismo_dia_4s"], errors="coerce").fillna(0).to_numpy(float)
        tot = m + p90
        return np.divide(m, tot, out=np.zeros_like(m), where=tot > 0)


class GestorModelo:
    def __init__(self):
        self.uri = os.environ.get("MODELO_URI", "models:/ecu911-modelo@champion")
        self.ttl = float(os.environ.get("MODELO_TTL_SEG", "30"))
        self.interruptor = os.environ.get("MODO_RESPALDO", "false").strip().lower() in ("1", "true", "si", "sí")
        self.respaldo = ReglaRespaldo()
        self.modelo = None
        self.info: dict = {"nombre": "ecu911-modelo", "version": None, "alias": None, "run_id": None,
                           "umbral_decision": None, "uri": self.uri, "fuente": None, "cargado_en": None}
        self.error_carga: str | None = None
        self._ultimo_chequeo = 0.0
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ carga
    def _resolver_registro(self):
        """models:/<nombre>@<alias> -> (nombre, alias, versión, run_id, umbral)."""
        import mlflow
        cuerpo = self.uri[len("models:/"):]
        nombre, _, alias = cuerpo.partition("@")
        v = mlflow.MlflowClient().get_model_version_by_alias(nombre, alias)
        return nombre, alias, int(v.version), v.run_id, float(v.tags.get("umbral_decision", "nan"))

    def cargar(self, forzar: bool = False) -> None:
        import mlflow
        with self._lock:
            self._ultimo_chequeo = time.time()
            try:
                if self.uri.startswith("models:/") and "@" in self.uri:
                    nombre, alias, version, run_id, umbral = self._resolver_registro()
                    if not forzar and self.modelo is not None and version == self.info["version"]:
                        return
                    modelo = mlflow.sklearn.load_model(f"models:/{nombre}/{version}")
                    info = {"nombre": nombre, "version": version, "alias": alias, "run_id": run_id,
                            "umbral_decision": umbral, "fuente": "mlflow"}
                else:                                   # copia local (CI / pruebas)
                    if not forzar and self.modelo is not None:
                        return
                    modelo = mlflow.sklearn.load_model(self.uri)
                    meta = json.loads((Path(self.uri) / "metadata_registro.json").read_text(encoding="utf-8"))
                    info = {"nombre": meta["nombre"], "version": int(meta["version"]), "alias": meta.get("alias"),
                            "run_id": meta["run_id"], "umbral_decision": float(meta["umbral_decision"]),
                            "fuente": "local"}
                if not np.isfinite(info["umbral_decision"]):
                    raise ValueError("la versión del modelo no tiene el tag umbral_decision")
                self.modelo = modelo
                self.info.update(info, cargado_en=datetime.now(timezone.utc).isoformat(timespec="seconds"))
                self.error_carga = None
                log.info("Modelo cargado: %s v%s (run %s)", info["nombre"], info["version"], info["run_id"])
            except Exception as e:                       # sin MLflow, alias inexistente, artefacto roto...
                self.error_carga = f"{type(e).__name__}: {str(e)[:300]}"
                log.warning("No se pudo cargar el modelo (%s). Se mantiene el modelo anterior o el respaldo.",
                            self.error_carga)

    def verificar(self) -> None:
        """Recarga si el alias apunta a otra versión (cada ttl segundos como máximo)."""
        if time.time() - self._ultimo_chequeo >= self.ttl:
            self.cargar()

    # ------------------------------------------------------------- predicción
    @property
    def usa_respaldo(self) -> bool:
        return self.interruptor or self.modelo is None

    def predecir(self, X: pd.DataFrame) -> tuple[np.ndarray, float, dict]:
        """Devuelve (probabilidades, umbral, metadatos de la respuesta)."""
        if not self.usa_respaldo:
            try:
                p = self.modelo.predict_proba(X)[:, 1]
                return p, self.info["umbral_decision"], {
                    "modelo": self.info["nombre"], "version_modelo": self.info["version"],
                    "alias": self.info["alias"], "run_id": self.info["run_id"],
                    "respaldo": False, "motivo_respaldo": None}
            except Exception as e:
                motivo = f"error_al_predecir: {type(e).__name__}"
                log.exception("Fallo del modelo al predecir; se usa el respaldo")
        else:
            motivo = "interruptor_activado" if self.interruptor else f"modelo_no_disponible: {self.error_carga}"
        return self.respaldo.predecir(X), ReglaRespaldo.umbral, {
            "modelo": "regla_estacional", "version_modelo": None, "alias": None, "run_id": None,
            "respaldo": True, "motivo_respaldo": motivo}
