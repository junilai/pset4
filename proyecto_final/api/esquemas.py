"""Esquemas de entrada y salida de la API (alineados con la firma del modelo registrado)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_CATEGORIAS = json.loads((Path(__file__).with_name("categorias.json")).read_text(encoding="utf-8"))
CANTONES: frozenset[str] = frozenset(_CATEGORIAS["cod_canton"])
REGIONES: frozenset[str] = frozenset(_CATEGORIAS["region"])

Conteo = Annotated[float, Field(ge=0)]
DiaSemana = Annotated[int, Field(ge=1, le=7)]
Binaria = Annotated[int, Field(ge=0, le=1)]


class Observacion(BaseModel):
    """Una fila de COLUMNAS_X (mismo orden que src.datos.COLUMNAS_X)."""
    model_config = ConfigDict(extra="forbid")

    cod_canton: str
    dia_semana: DiaSemana
    n_emergencias: Conteo
    n_seguridad_ciudadana: Conteo
    n_gestion_sanitaria: Conteo
    n_transito_movilidad: Conteo
    n_servicios_municipales: Conteo
    n_gestion_siniestros: Conteo
    n_servicio_militar: Conteo
    n_gestion_riesgos: Conteo
    n_sin_servicio: Conteo
    lag_1d: Conteo
    lag_7d: Conteo
    lag_14d: Conteo
    lag_28d: Conteo
    media_prev_7d: Conteo
    media_prev_28d: Conteo
    prom_4_mismo_dia: Conteo
    tendencia_7_28: Annotated[float, Field(gt=0)]
    dow_obj: DiaSemana
    mes_obj: Annotated[int, Field(ge=1, le=12)]
    es_feriado_obj: Binaria
    es_feriado: Binaria
    region: str

    @field_validator("cod_canton")
    @classmethod
    def _canton_conocido(cls, v: str) -> str:
        if v not in CANTONES:
            raise ValueError(f"cod_canton '{v}' no está entre los cantones de entrenamiento")
        return v

    @field_validator("region")
    @classmethod
    def _region_conocida(cls, v: str) -> str:
        if v not in REGIONES:
            raise ValueError(f"region '{v}' no está entre las regiones de entrenamiento")
        return v


class SolicitudPrediccion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    horizonte: Literal[3, 7]
    observaciones: Annotated[list[Observacion], Field(min_length=1, max_length=5000)]
    lote_id: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _una_observacion_o_lista(cls, datos):
        """Acepta una sola observación (objeto) o una lista; se normaliza a lista."""
        if isinstance(datos, dict) and isinstance(datos.get("observaciones"), dict):
            datos = {**datos, "observaciones": [datos["observaciones"]]}
        return datos


class RespuestaPrediccion(BaseModel):
    id_prediccion: str
    probabilidad: float
    decision: Literal["alertar", "no_alertar"]
    accion: str
    version_modelo: str | None
    run_id: str | None
    horizonte: int
    umbral: float | None  # None cuando decide la regla de respaldo
    respaldo: bool
