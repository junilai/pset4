"""Servicio FastAPI: predicción con el champion, respaldo por regla de negocio y registro."""
from __future__ import annotations

import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from fastapi import Body, FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.exception_handlers import request_validation_exception_handler
from pydantic import BaseModel

from api.esquemas import RespuestaPrediccion, SolicitudPrediccion
from api.modelos import META_VACIA, FuenteMlflow, GestorModelos
from api.registro import Registro, leer_solicitudes, registrar_solicitud, registro_desde_env
from src.datos import COLUMNAS_X
from src.produccion import ACCIONES, UMBRALES, cargar_p90, decidir, regla_respaldo

log = logging.getLogger(__name__)
RUTA_P90 = Path(__file__).with_name("p90_entrenamiento.csv")
HORIZONTES = (3, 7)


class CuerpoRespaldo(BaseModel):
    activo: bool


def _a_dataframe(solicitud: SolicitudPrediccion) -> pd.DataFrame:
    """Observaciones validadas -> DataFrame con COLUMNAS_X; numéricas float64 como en la firma."""
    df = pd.DataFrame([o.model_dump() for o in solicitud.observaciones])[list(COLUMNAS_X)]
    num = [c for c in COLUMNAS_X if c not in ("cod_canton", "region")]
    df[num] = df[num].astype("float64")
    return df


def crear_app(gestor: GestorModelos, registro: Registro, p90: pd.DataFrame, modo_respaldo: bool,
              token_admin: str | None = None, ruta_log_sistema: Path | str | None = None) -> FastAPI:
    @asynccontextmanager
    async def ciclo_vida(_app):
        for h in HORIZONTES:  # precarga; si MLflow está caído, queda en respaldo
            gestor.obtener(h)
        yield

    app = FastAPI(title="ECU 911 - demanda alta", lifespan=ciclo_vida)
    app.state.modo_respaldo = modo_respaldo

    @app.middleware("http")
    async def medir(request: Request, call_next):
        t0 = time.perf_counter()
        request.state.n = 0
        request.state.lote_id = None
        request.state.horizonte = None
        try:
            resp = await call_next(request)
            status = resp.status_code
        except Exception:
            registrar_solicitud(500, (time.perf_counter() - t0) * 1000, request.state.n, ruta_log_sistema,
                                request.state.lote_id, request.state.horizonte)
            raise
        try:
            registrar_solicitud(status, (time.perf_counter() - t0) * 1000, request.state.n, ruta_log_sistema,
                                request.state.lote_id, request.state.horizonte)
        except Exception as exc:
            log.warning("no se pudo escribir el log de sistema: %s", exc)
        return resp

    @app.exception_handler(RequestValidationError)
    async def validacion(request: Request, exc: RequestValidationError):
        # El 422 también debe quedar asociado a su lote en el log de sistema.
        if isinstance(exc.body, dict):
            request.state.lote_id = exc.body.get("lote_id")
            request.state.horizonte = exc.body.get("horizonte")
        return await request_validation_exception_handler(request, exc)

    @app.get("/sistema/{lote_id}")
    def sistema(lote_id: str):
        return leer_solicitudes(lote_id, ruta_log_sistema)

    @app.get("/salud")
    def salud():
        return {"estado": "ok",
                "modelos": {str(h): gestor.obtener(h, refrescar=False)[0] is not None for h in HORIZONTES},
                "modo_respaldo": app.state.modo_respaldo}

    @app.get("/modelo")
    def modelo():
        return {str(h): {k: gestor.obtener(h)[1].get(k) for k in META_VACIA} for h in HORIZONTES}

    @app.post("/admin/respaldo")
    def admin_respaldo(cuerpo: CuerpoRespaldo, x_token: str | None = Header(default=None)):
        if not token_admin or x_token != token_admin:
            raise HTTPException(status_code=403, detail="Token inválido")
        app.state.modo_respaldo = cuerpo.activo
        return {"modo_respaldo": app.state.modo_respaldo}

    @app.post("/predecir")
    def predecir(solicitud: SolicitudPrediccion, request: Request):
        t0 = time.perf_counter()
        h = solicitud.horizonte
        request.state.n = len(solicitud.observaciones)
        request.state.lote_id, request.state.horizonte = solicitud.lote_id, h
        X = _a_dataframe(solicitud)
        modelo, meta = gestor.obtener(h)
        resultado = None
        if modelo is not None and not app.state.modo_respaldo:
            try:
                probs = modelo.predict_proba(X)[:, 1]
                resultado = pd.DataFrame({"probabilidad": probs,
                                          "decision": [decidir(float(p), h) for p in probs],
                                          "respaldo": False})
            except Exception as exc:
                log.warning("falló el modelo, uso respaldo: %s", exc)
        if resultado is None:
            resultado = regla_respaldo(X, p90, h).reset_index(drop=True)
            meta = {**META_VACIA}
        usa_respaldo = bool(resultado["respaldo"].iloc[0])
        umbral = None if usa_respaldo else UMBRALES[h]

        ahora = datetime.now(timezone.utc).isoformat()
        latencia = (time.perf_counter() - t0) * 1000
        respuestas, filas = [], []
        for entrada, r in zip(solicitud.observaciones, resultado.itertuples(index=False)):
            id_pred = str(uuid.uuid4())
            respuestas.append(RespuestaPrediccion(
                id_prediccion=id_pred, probabilidad=float(r.probabilidad), decision=r.decision,
                accion=ACCIONES[r.decision], version_modelo=meta.get("version"),
                run_id=meta.get("run_id"), horizonte=h, umbral=umbral, respaldo=usa_respaldo))
            filas.append({
                "id_prediccion": id_pred, "ts": ahora, "lote_id": solicitud.lote_id, "horizonte": h,
                "entradas": json.dumps(entrada.model_dump()), "probabilidad": float(r.probabilidad),
                "decision": r.decision, "respaldo": usa_respaldo, "nombre_modelo": meta.get("nombre"),
                "version_modelo": meta.get("version"), "run_id": meta.get("run_id"),
                "latencia_ms": round(latencia, 3), "status": 200})
        try:
            registro.guardar(filas)
        except Exception as exc:  # el registro nunca rompe la respuesta
            log.error("no se pudo registrar el lote: %s", exc)
        return {"predicciones": [r.model_dump() for r in respuestas]}

    return app


def construir_app_desde_env() -> FastAPI:
    # Que MLflow caído falle rápido en vez de reintentar durante minutos.
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "5")
    uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5001")
    if uri:
        try:
            import mlflow
            mlflow.set_tracking_uri(uri)
        except Exception as exc:
            log.warning("MLflow no disponible: %s", exc)
    return crear_app(
        GestorModelos(FuenteMlflow("champion"), ttl_s=30), registro_desde_env(),
        cargar_p90(RUTA_P90), os.getenv("MODO_RESPALDO", "").lower() in ("1", "true", "si", "sí"),
        token_admin=os.getenv("ADMIN_TOKEN"))


app = construir_app_desde_env()
