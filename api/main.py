"""
API de predicción de alta demanda ECU 911 (t+3).

  GET  /salud           estado del servicio y si el modelo cargó
  GET  /modelo          nombre, versión, alias y run_id del modelo en uso
  POST /predecir        un cantón -> probabilidad, decisión, acción, versión e id de la predicción
  POST /predecir_lote   hasta 1000 cantones en una solicitud (lo usa el flujo batch de Kestra)
  POST /admin/respaldo  interruptor: usar la regla de negocio en vez del modelo   (X-Admin-Token)
  POST /admin/recargar  fuerza la consulta del alias en MLflow                     (X-Admin-Token)
  POST /admin/vaciar    escribe ya los registros pendientes en Snowflake           (X-Admin-Token)

Ejecutar:  uvicorn api.main:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import json
import logging
import os
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from api.esquemas import (COLUMNAS_MODELO, CambioRespaldo, EntradaPrediccion, InfoModelo,
                          LoteEntrada, SalidaLote, SalidaPrediccion, Salud)
from api.modelo import GestorModelo
from api.registro import Registro
from src.operacion import ACCION, DECISION_ALERTA, DECISION_NORMAL

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
HORIZONTE_DIAS = 3

gestor = GestorModelo()
registro = Registro()


@asynccontextmanager
async def ciclo_de_vida(app: FastAPI):
    gestor.cargar(forzar=True)       # si falla, la API arranca igual en modo respaldo
    registro.iniciar()
    yield
    registro.detener()


app = FastAPI(title="ECU 911 · Alta demanda por cantón (t+3)", version="1.0.0", lifespan=ciclo_de_vida)


# ---------------------------------------------------------------------- utilidades
def _ahora() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


@app.middleware("http")
async def registrar_solicitud(request: Request, call_next):
    t0 = time.perf_counter()
    request.state.id_solicitud = str(uuid.uuid4())
    respuesta = await call_next(request)
    if request.url.path.startswith(("/predecir", "/salud", "/modelo")):
        lote = request.query_params.get("lote")
        registro.agregar("SOLICITUDES", [{
            "id_solicitud": request.state.id_solicitud, "ts": _ahora(), "metodo": request.method,
            "endpoint": request.url.path, "lote": int(lote) if lote and lote.isdigit() else None,
            "codigo_http": respuesta.status_code, "n_registros": getattr(request.state, "n_registros", None),
            "latencia_ms": (time.perf_counter() - t0) * 1000}])
    return respuesta


@app.exception_handler(RequestValidationError)
async def entrada_invalida(request: Request, exc: RequestValidationError):
    campos = [{"campo": ".".join(str(p) for p in e["loc"] if p != "body"), "error": e["msg"],
               "tipo": e["type"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content={
        "detalle": "Entrada inválida: revise los campos indicados", "campos": campos})


def verificar_token(x_admin_token: str | None = Header(default=None)):
    esperado = os.environ.get("ADMIN_TOKEN", "")
    if not esperado or not x_admin_token or not secrets.compare_digest(x_admin_token, esperado):
        raise HTTPException(status_code=401, detail="Token de administración inválido")


def _predecir(entradas: list[EntradaPrediccion], endpoint: str, lote: int | None,
              request: Request) -> list[SalidaPrediccion]:
    t0 = time.perf_counter()
    gestor.verificar()
    X = pd.DataFrame([e.model_dump(include=set(COLUMNAS_MODELO)) for e in entradas])[COLUMNAS_MODELO]
    X = X.astype({c: "float64" for c in COLUMNAS_MODELO[9:]})        # None -> NaN (imputación del pipeline)
    prob, umbral, meta = gestor.predecir(X)
    latencia = (time.perf_counter() - t0) * 1000 / len(entradas)
    ts = _ahora()
    salidas, filas = [], []
    for e, p in zip(entradas, prob):
        decision = DECISION_ALERTA if p >= umbral else DECISION_NORMAL
        fecha_obj = e.fecha + timedelta(days=HORIZONTE_DIAS) if e.fecha else None
        s = SalidaPrediccion(id_prediccion=str(uuid.uuid4()), cod_canton=e.cod_canton, fecha=e.fecha,
                             fecha_objetivo=fecha_obj, probabilidad=float(p), umbral=float(umbral),
                             decision=decision, accion=ACCION[decision], latencia_ms=round(latencia, 3),
                             **meta)
        salidas.append(s)
        filas.append({"id_prediccion": s.id_prediccion, "ts_prediccion": ts,
                      "id_solicitud": request.state.id_solicitud, "endpoint": endpoint, "lote": lote,
                      "cod_canton": e.cod_canton, "fecha": e.fecha, "fecha_objetivo": fecha_obj,
                      "entradas": json.dumps(e.model_dump(mode="json", include=set(COLUMNAS_MODELO))),
                      "probabilidad": s.probabilidad, "umbral": s.umbral, "decision": decision,
                      "modelo_nombre": s.modelo, "modelo_version": s.version_modelo, "modelo_alias": s.alias,
                      "run_id": s.run_id, "respaldo": s.respaldo, "motivo_respaldo": s.motivo_respaldo,
                      "latencia_ms": latencia})
    registro.agregar("PREDICCIONES", filas)
    request.state.n_registros = len(entradas)
    return salidas


# ---------------------------------------------------------------------- endpoints
@app.get("/salud", response_model=Salud)
def salud():
    gestor.verificar()
    return Salud(estado="ok" if not gestor.usa_respaldo else "degradado",
                 modelo_cargado=gestor.modelo is not None,
                 modo="respaldo" if gestor.usa_respaldo else "modelo",
                 interruptor_respaldo=gestor.interruptor, error_carga=gestor.error_carga,
                 registros_pendientes=registro.pendientes, destino_registro=registro.destino)


@app.get("/modelo", response_model=InfoModelo)
def modelo():
    gestor.verificar()
    return InfoModelo(**gestor.info)


@app.post("/predecir", response_model=SalidaPrediccion)
def predecir(entrada: EntradaPrediccion, request: Request,
             lote: int | None = Query(default=None, ge=0, description="Lote de la simulación (opcional)")):
    return _predecir([entrada], "/predecir", lote, request)[0]


@app.post("/predecir_lote", response_model=SalidaLote)
def predecir_lote(cuerpo: LoteEntrada, request: Request,
                  lote: int | None = Query(default=None, ge=0, description="Lote de la simulación (opcional)")):
    salidas = _predecir(cuerpo.registros, "/predecir_lote", lote, request)
    return SalidaLote(n=len(salidas), predicciones=salidas)


@app.post("/admin/respaldo", dependencies=[Depends(verificar_token)])
def cambiar_respaldo(cambio: CambioRespaldo):
    gestor.interruptor = cambio.activar
    logging.getLogger("api").warning("Interruptor de respaldo %s", "ACTIVADO" if cambio.activar else "desactivado")
    return {"interruptor_respaldo": gestor.interruptor, "modo": "respaldo" if gestor.usa_respaldo else "modelo"}


@app.post("/admin/recargar", dependencies=[Depends(verificar_token)])
def recargar():
    gestor.cargar()
    return {"modelo": gestor.info, "error_carga": gestor.error_carga}


@app.post("/admin/vaciar", dependencies=[Depends(verificar_token)])
def vaciar():
    registro.vaciar()
    return {"registros_pendientes": registro.pendientes, "destino": registro.destino}
