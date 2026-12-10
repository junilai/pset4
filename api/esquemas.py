"""
Esquemas de entrada y salida de la API.

La entrada coincide con la firma registrada en MLflow para ecu911-modelo (17 columnas,
mismos nombres y tipos: string / long / boolean / double). Además valida rangos y las
categorías vistas en entrenamiento (api/recursos/categorias.json). Una entrada inválida
devuelve 422 indicando el campo que falló.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

RECURSOS = Path(__file__).resolve().parent / "recursos"
CATEGORIAS = json.loads((RECURSOS / "categorias.json").read_text(encoding="utf-8"))
CANTONES = frozenset(CATEGORIAS["cod_canton"])
Region = Literal[tuple(CATEGORIAS["region"])]   # Costa, Sierra, Amazonía, Insular, No delimitada

# Máximo plausible de emergencias diarias en un cantón: ~3x el máximo histórico (Guayaquil/Quito)
MAX_CONTEO = 10_000

# Columnas del modelo en el orden de la firma de MLflow
COLUMNAS_MODELO = ["cod_canton", "dia_semana", "dia_semana_obj", "mes_obj", "region",
                   "es_feriado", "es_feriado_t3", "es_fin_de_semana_obj",
                   "n_emergencias", "lag_1d", "lag_7d", "lag_14d", "lag_28d",
                   "media_prev_7d", "media_prev_28d", "media_mismo_dia_4s", "media_anio_previo"]


def _conteo(desc: str):
    return Field(default=None, ge=0, le=MAX_CONTEO, description=desc)


class EntradaPrediccion(BaseModel):
    """Un cantón al cierre del día t. Se predice si en t+3 tendrá alta demanda."""
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "cod_canton": "0901", "fecha": "2026-08-01", "dia_semana": 6, "dia_semana_obj": 2,
        "mes_obj": 8, "region": "Costa", "es_feriado": False, "es_feriado_t3": False,
        "es_fin_de_semana_obj": False, "n_emergencias": 1650, "lag_1d": 1580.0, "lag_7d": 1610.0,
        "lag_14d": 1555.0, "lag_28d": 1490.0, "media_prev_7d": 1602.4, "media_prev_28d": 1571.3,
        "media_mismo_dia_4s": 1540.5, "media_anio_previo": 1498.0}})

    cod_canton: str = Field(pattern=r"^\d{4}$", description="Código INEC del cantón (4 dígitos)")
    fecha: date | None = Field(default=None, description="Día t (cierre). Solo trazabilidad: no entra al modelo")
    dia_semana: int = Field(ge=1, le=7, description="Día de la semana de t (1 = lunes)")
    dia_semana_obj: int = Field(ge=1, le=7, description="Día de la semana de t+3")
    mes_obj: int = Field(ge=1, le=12, description="Mes de t+3")
    region: Region
    es_feriado: bool
    es_feriado_t3: bool
    es_fin_de_semana_obj: bool
    n_emergencias: int = Field(ge=0, le=MAX_CONTEO, description="Emergencias del día t")
    lag_1d: float | None = _conteo("Emergencias de t-1")
    lag_7d: float | None = _conteo("Emergencias de t-7")
    lag_14d: float | None = _conteo("Emergencias de t-14")
    lag_28d: float | None = _conteo("Emergencias de t-28")
    media_prev_7d: float | None = _conteo("Media de t-7..t-1")
    media_prev_28d: float | None = _conteo("Media de t-28..t-1")
    media_mismo_dia_4s: float | None = _conteo("Media de los 4 días previos con el día de semana de t+3")
    media_anio_previo: float | None = _conteo("Media de 7 días centrados en t+3 del año anterior")

    @field_validator("cod_canton")
    @classmethod
    def canton_conocido(cls, v: str) -> str:
        if v not in CANTONES:
            raise ValueError(f"cantón '{v}' no visto en entrenamiento")
        return v


class LoteEntrada(BaseModel):
    model_config = ConfigDict(extra="forbid")
    registros: list[EntradaPrediccion] = Field(min_length=1, max_length=1000)


Decision = Literal["alertar", "operacion_normal"]


class SalidaPrediccion(BaseModel):
    id_prediccion: str
    cod_canton: str
    fecha: date | None
    fecha_objetivo: date | None
    probabilidad: float = Field(ge=0, le=1)
    umbral: float
    decision: Decision
    accion: str
    modelo: str
    version_modelo: int | None
    alias: str | None
    run_id: str | None
    respaldo: bool
    motivo_respaldo: str | None = None
    latencia_ms: float


class SalidaLote(BaseModel):
    n: int
    predicciones: list[SalidaPrediccion]


class Salud(BaseModel):
    estado: Literal["ok", "degradado"]
    modelo_cargado: bool
    modo: Literal["modelo", "respaldo"]
    interruptor_respaldo: bool
    error_carga: str | None
    registros_pendientes: int
    destino_registro: str


class InfoModelo(BaseModel):
    nombre: str
    version: int | None
    alias: str | None
    run_id: str | None
    umbral_decision: float | None
    uri: str
    fuente: str
    cargado_en: str | None


class CambioRespaldo(BaseModel):
    activar: bool
