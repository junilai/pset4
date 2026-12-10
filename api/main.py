"""Servicio t+3, tablero autenticado y operaciones de orquestación."""
from contextlib import asynccontextmanager
from datetime import date, datetime, timezone
import hmac
import json
import logging
import os
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Annotated, Literal
from urllib.parse import urlsplit
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from api.esquemas import Salida, Solicitud
from api.inferencia import puntuar
from api.registro import Registro
from api.seguridad import Accesos, COOKIE, TTL
from src.almacen import Almacen
from src.politica import MODELO

log = logging.getLogger(__name__)
WEB = Path(__file__).resolve().parents[1] / "web"


class Login(BaseModel):
    model_config = ConfigDict(extra="forbid")
    usuario: Annotated[str, Field(min_length=3, max_length=64, pattern=r"^[a-z0-9._-]+$")]
    clave: Annotated[str, Field(min_length=1, max_length=256)]


class Lote(BaseModel):
    lote: Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,40}$")]
    desde: date
    hasta: date
    inducir: bool = False


class Observar(BaseModel):
    lote: Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,40}$")]
    observado: date


class Entrenar(BaseModel):
    lote: Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,40}$")] | None = None
    motivo: Literal["desempeno", "calendario", "investigacion_replay"]


class Aprobar(BaseModel):
    evento: Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]
    aprueba: bool
    motivo: Annotated[str, Field(min_length=4, max_length=300)]
    persona: Annotated[str, Field(min_length=1, max_length=100)]


def crear_api(registro=None, almacen=None, accesos=None, perfil=None, secure=None):
    load_dotenv()
    uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001")
    reg = registro or Registro(uri)
    origen = os.getenv("PUBLIC_ORIGIN", "http://127.0.0.1:8000").rstrip("/")
    seguro = origen.startswith("https://") if secure is None else secure
    destino = urlsplit(origen)
    local = destino.scheme == "http" and destino.hostname in {"127.0.0.1", "localhost"}
    if not destino.hostname or destino.path or destino.query or destino.fragment or destino.username:
        raise RuntimeError("PUBLIC_ORIGIN debe contener esquema y hostname exclusivamente")
    if not local and destino.scheme != "https":
        raise RuntimeError("PUBLIC_ORIGIN externo requiere HTTPS")
    control = Lock()

    @asynccontextmanager
    async def inicializar(app):
        app.state.db = almacen or Almacen(os.getenv("OPS_DB", "runtime/operacion.sqlite"))
        app.state.auth = accesos or Accesos(os.getenv("AUTH_DB", "runtime/accesos.sqlite"))
        yield

    app = FastAPI(title="ECU 911 · Pulso Operativo", docs_url=None, redoc_url=None,
                  openapi_url=None, lifespan=inicializar)
    hosts = os.getenv("ALLOWED_HOSTS", "localhost,127.0.0.1,api,testserver").split(",")
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=[x.strip() for x in hosts])
    app.mount("/static", StaticFiles(directory=WEB), name="static")

    def datos_perfil():
        if perfil is not None:
            return perfil
        path = Path(os.getenv("PERFIL_PATH", "data/perfil.json"))
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}

    def forzado():
        return os.getenv("FORZAR_RESPALDO", "0") == "1"

    @app.middleware("http")
    async def protecciones(request, call_next):
        inicio = perf_counter()
        ruta = request.url.path
        if request.method == "POST":
            try:
                longitud = int(request.headers.get("content-length", "-1"))
            except ValueError:
                longitud = -1
            if not 0 <= longitud <= 16384 or request.headers.get("transfer-encoding"):
                response = JSONResponse({"detail": "Tamaño de solicitud no permitido"}, status_code=413)
            elif not request.headers.get("content-type", "").split(";")[0].strip() == "application/json":
                response = JSONResponse({"detail": "Se requiere application/json"}, status_code=415)
            else:
                response = await call_next(request)
        else:
            response = await call_next(request)
        response.headers["Content-Security-Policy"] = (
            "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; "
            "connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        if seguro:
            response.headers["Strict-Transport-Security"] = "max-age=31536000"
        if not ruta.startswith("/static/"):
            response.headers["Cache-Control"] = "no-store"
        if ruta == "/predecir" and request.method == "POST":
            ahora = datetime.now(timezone.utc)
            event_id = uuid4().hex
            try:
                app.state.db.guardar("http", [(event_id, {
                    "id": event_id, "timestamp": ahora.isoformat(), "fecha": ahora.date().isoformat(),
                    "status": response.status_code, "latencia_ms": (perf_counter()-inicio) * 1000,
                })])
            except Exception as exc:
                log.error("No se guardó telemetría HTTP (%s)", type(exc).__name__)
        return response

    @app.exception_handler(RequestValidationError)
    async def validacion(_request, exc):
        return JSONResponse(status_code=422, content={"detail": [
            {"loc": list(x["loc"]), "msg": x["msg"], "type": x["type"]} for x in exc.errors()
        ]})

    def usuario(request: Request):
        token = request.cookies.get(COOKIE)
        identidad = app.state.auth.sesion(token)
        if not identidad:
            raise HTTPException(401, "Inicia sesión para continuar")
        return identidad

    def origen_valido(request):
        if request.headers.get("origin") != origen:
            raise HTTPException(403, "Origen no autorizado")

    def csrf(request):
        origen_valido(request)
        token = request.cookies.get(COOKIE, "")
        enviado = request.headers.get("x-csrf-token", "")
        if len(enviado) != 64 or not hmac.compare_digest(Accesos.csrf(token).encode(), enviado.encode()):
            raise HTTPException(403, "Protección CSRF")

    def clave_servicio(request, env):
        key = os.getenv(env, "")
        cabecera = request.headers.get("authorization", "")
        if len(key) < 32 or not hmac.compare_digest(("Bearer " + key).encode(), cabecera.encode()):
            raise HTTPException(403, "Operación interna no autorizada")

    def worker(request: Request):
        clave_servicio(request, "WORKER_TOKEN")

    def lector_interno(request: Request):
        clave_servicio(request, "METRICS_TOKEN")

    def aprobador_interno(request: Request):
        clave_servicio(request, "APPROVAL_TOKEN")

    @app.get("/", include_in_schema=False)
    def inicio():
        return FileResponse(WEB / "index.html")

    @app.get("/salud")
    def salud():
        activa = reg.actual()
        return {"estado": "respaldo" if forzado() or activa is None else "operativo",
                "modelo_cargado": activa is not None, "respaldo_configurado": bool(datos_perfil().get("p90"))}

    @app.post("/sesion")
    def entrar(login: Login, request: Request, response: Response):
        origen_valido(request)
        token, status = app.state.auth.entrar(login.usuario, login.clave, request.client.host if request.client else "local")
        if not token:
            raise HTTPException(status, "Inténtalo más tarde" if status == 429 else "Credenciales incorrectas",
                                headers={"Retry-After": "900"} if status == 429 else None)
        response.set_cookie(COOKIE, token, max_age=TTL, httponly=True, secure=seguro, samesite="strict", path="/")
        return {**app.state.auth.sesion(token), "csrf": Accesos.csrf(token)}

    @app.get("/sesion")
    def sesion(request: Request, identidad=Depends(usuario)):
        return {**identidad, "csrf": Accesos.csrf(request.cookies[COOKIE])}

    @app.post("/salir")
    def salir(request: Request, response: Response, _=Depends(usuario)):
        csrf(request)
        app.state.auth.salir(request.cookies.get(COOKIE))
        response.delete_cookie(COOKIE, path="/", secure=seguro, httponly=True, samesite="strict")
        return {"sesion": "cerrada"}

    @app.get("/modelo")
    def modelo(_=Depends(usuario)):
        ref = reg.actual()
        meta = ref.datos() if ref else {"nombre": MODELO, "alias": "champion", "version": None,
                                        "run_id": None, "umbral": None}
        return {**meta, "modo": "respaldo" if ref is None or forzado() else "champion"}

    @app.get("/contrato")
    def contrato(_=Depends(usuario)):
        return Solicitud.model_json_schema()

    @app.post("/predecir", response_model=Salida)
    def predecir(entrada: Solicitud, request: Request, identidad=Depends(usuario)):
        csrf(request)
        if identidad["rol"] != "operador":
            raise HTTPException(403, "La predicción requiere el rol operador")
        base = datos_perfil()
        if base.get("p90") and f"{entrada.cod_canton}:{entrada.dow_obj}" not in base["p90"]:
            raise HTTPException(422, [{"loc": ["body", "cod_canton"],
                                      "msg": "Cantón sin cobertura en el perfil", "type": "coverage"}])
        ref = reg.actual()
        fila = puntuar([entrada.model_dump(exclude={"fecha"})], [entrada.fecha], ref, base,
                       motivo="interruptor_respaldo" if forzado() else None)[0]
        try:
            app.state.db.guardar("predicciones", [(fila["id_prediccion"], fila)])
        except Exception as exc:
            log.error("Predicción sin almacenamiento durable (%s)", type(exc).__name__)
            raise HTTPException(503, "No se pudo registrar la predicción")
        return fila

    def datos_tablero():
        return {"lotes": app.state.db.leer("monitoreo", 60),
                "alertas": app.state.db.leer("alertas", 150),
                "reentrenamientos": app.state.db.leer("reentrenamientos", 30)}

    @app.get("/tablero")
    def tablero(_=Depends(usuario)):
        return datos_tablero()

    @app.get("/interno/metricas", dependencies=[Depends(lector_interno)])
    def metricas():
        return datos_tablero()

    def simulacion():
        from src.simulacion import Simulacion
        return Simulacion(app.state.db, reg, datos_perfil(), os.getenv("OPS_SOURCE", "local"), os.getenv("OBT_PATH"))

    def sync():
        if os.getenv("OPS_SOURCE", "local") == "snowflake":
            from src.snow import sincronizar
            return sincronizar(app.state.db)
        return {}

    @app.post("/interno/lote", dependencies=[Depends(worker)])
    def lote(entrada: Lote):
        estres = os.getenv("OPS_SCENARIO", "normal") == "estres"
        if estres or entrada.lote in {"E01", "E02"}:
            from src.simulacion import plan_estres
            datos_exactos = entrada.lote, entrada.desde, entrada.hasta, entrada.inducir
            if not estres or os.getenv("OPS_SOURCE", "local") != "local" or datos_exactos not in plan_estres():
                raise HTTPException(403, "El escenario de estrés requiere su entorno local aislado")
        if (entrada.inducir and os.getenv("OPS_SOURCE", "local") == "snowflake"
                and os.getenv("ALLOW_INDUCED_DRIFT") != "1"):
            raise HTTPException(403, "La prueba inducida requiere un entorno de demostración")
        try:
            with control:
                data = simulacion().producir(entrada.lote, entrada.desde, entrada.hasta, entrada.inducir, forzado())
                sync()
                return data
        except (ValueError, KeyError):
            raise HTTPException(409, "Lote inválido o datos insuficientes. Consulta el perfil y fechas.")

    @app.post("/interno/monitorear", dependencies=[Depends(worker)])
    def monitorear(entrada: Observar):
        try:
            with control:
                sim = simulacion()
                resultados = []
                for registro_lote in sim.db.leer("control"):
                    if "madura" in registro_lote and registro_lote["lote"] != entrada.lote:
                        if registro_lote["madura"] <= entrada.observado.isoformat():
                            resultados.append(sim.monitorear(registro_lote["lote"], entrada.observado))
                valor = sim.monitorear(entrada.lote, entrada.observado)
                resultados.append(valor)
                sync()
                candidatos = [x for x in resultados if x["maduro"]]
                reciente = max(candidatos, key=lambda x: x["hasta"], default=None)
                return {**valor, "alertas": [a for a in app.state.db.leer("alertas") if a["lote"] == entrada.lote],
                        "lote_reentrenar": reciente["lote"] if reciente and reciente["disparar_reentreno"] else ""}
        except (ValueError, KeyError):
            raise HTTPException(409, "No fue posible monitorear el lote")

    @app.post("/interno/reentrenar", dependencies=[Depends(worker)])
    def entrenar(entrada: Entrenar):
        from src.reentrenar import Reentrenamiento
        try:
            with control:
                clave = entrada.lote
                if clave is None:
                    maduros = [x for x in app.state.db.leer("monitoreo") if x["maduro"]]
                    if not maduros:
                        return {"estado": "sin_lote_maduro"}
                    clave = max(maduros, key=lambda x: x["hasta"])["lote"]
                resultado = Reentrenamiento(simulacion()).preparar(clave, entrada.motivo)
                sync()
                return resultado
        except (ValueError, KeyError):
            raise HTTPException(409, "El lote no cumple los requisitos de reentrenamiento")

    @app.post("/interno/decidir", dependencies=[Depends(aprobador_interno)])
    def decidir(entrada: Aprobar):
        from src.reentrenar import Reentrenamiento
        try:
            with control:
                evento = Reentrenamiento(simulacion()).decidir(**entrada.model_dump())
                sync()
                return evento
        except (ValueError, KeyError):
            raise HTTPException(409, "La decisión requiere una comparación vigente")

    @app.post("/interno/sync", dependencies=[Depends(worker)])
    def sincronizar():
        with control:
            return sync()

    return app


app = crear_api()
