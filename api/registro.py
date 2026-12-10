"""Resuelve el alias a una versión inmutable antes de cargar su artefacto."""
from dataclasses import dataclass
import logging
import time
from threading import Lock

from src.politica import FIN_TRAIN_PSET3, MODELO, RUN_PSET3

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Version:
    modelo: object
    version: str
    run_id: str
    umbral: float
    sha256: str
    tabla: str
    corte: str
    fuente: str

    def datos(self):
        return {
            "nombre": MODELO, "alias": "champion", "version": self.version,
            "run_id": self.run_id, "umbral": self.umbral, "snapshot_sha256": self.sha256,
            "tabla_origen": self.tabla, "corte_entrenamiento": self.corte, "fuente": self.fuente,
        }


class Registro:
    def __init__(self, uri, intervalo=15):
        self.uri = uri
        self.intervalo = intervalo
        self._lock = Lock()
        self._consulta = float("-inf")
        self._activo = None

    def client(self):
        from mlflow.tracking import MlflowClient
        return MlflowClient(tracking_uri=self.uri, registry_uri=self.uri)

    def cargar(self, mv):
        from mlflow import sklearn
        from mlflow.models import get_model_info
        from src.datos import COLUMNAS_X

        uri = f"models:/{MODELO}/{mv.version}"
        run = self.client().get_run(mv.run_id).data
        firma = get_model_info(uri).signature
        if firma is None or firma.inputs.input_names() != COLUMNAS_X:
            raise ValueError("La firma del modelo no coincide con el contrato de PSet 3")
        model = sklearn.load_model(uri)
        if list(model.classes_) != [0, 1] or not callable(getattr(model, "predict_proba", None)):
            raise ValueError("El artefacto no cumple el contrato de inferencia")
        umbral_param = run.params.get("umbral_negocio")
        if umbral_param is None:
            umbral_param = run.metrics["umbral_negocio"]
        umbral = float(umbral_param)
        if not 0 <= umbral <= 1:
            raise ValueError("Umbral inválido")
        corte = run.params.get("train_end")
        if not corte:
            corte = FIN_TRAIN_PSET3 if mv.run_id == RUN_PSET3 else run.params.get("fecha_corte", "")
        return Version(model, str(mv.version), mv.run_id, umbral,
                       run.params["dataset_sha256"], run.params["tabla_origen"],
                       corte,
                       run.tags.get("entorno", "pset3"))

    def actual(self, renovar=False):
        import mlflow
        with self._lock:
            if not renovar and time.monotonic() - self._consulta < self.intervalo:
                return self._activo
            self._consulta = time.monotonic()
            mlflow.set_tracking_uri(self.uri)
            mlflow.set_registry_uri(self.uri)
            try:
                version = self.client().get_model_version_by_alias(MODELO, "champion")
                if self._activo is None or str(version.version) != self._activo.version:
                    self._activo = self.cargar(version)
            except Exception as exc:
                log.warning("Registry o modelo indisponible (%s)", type(exc).__name__)
                self._activo = None
            return self._activo
