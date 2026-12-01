"""Contrato de inferencia de PSet 3 y sobre de trazabilidad de PSet 4."""
from datetime import date, timedelta
from typing import Annotated, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.datos import COLUMNAS_X, SERVICIOS
from src.politica import HORIZONTE

Conteo = Annotated[int, Field(strict=True, ge=0, le=100_000)]
NoNegativo = Annotated[float, Field(strict=True, ge=0, le=100_000, allow_inf_nan=False)]
Dia = Annotated[int, Field(strict=True, ge=1, le=7)]
Mes = Annotated[int, Field(strict=True, ge=1, le=12)]
Bandera = Annotated[int, Field(strict=True, ge=0, le=1)]


class Entrada(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cod_canton: Annotated[str, Field(pattern=r"^\d{4}$")]
    dia_semana: Dia
    n_emergencias: Conteo
    n_seguridad_ciudadana: Conteo
    n_gestion_sanitaria: Conteo
    n_transito_movilidad: Conteo
    n_servicios_municipales: Conteo
    n_gestion_siniestros: Conteo
    n_servicio_militar: Conteo
    n_gestion_riesgos: Conteo
    n_sin_servicio: Conteo
    lag_1d: NoNegativo
    lag_7d: NoNegativo
    lag_14d: NoNegativo
    lag_28d: NoNegativo
    media_prev_7d: NoNegativo
    media_prev_28d: NoNegativo
    prom_4_mismo_dia: NoNegativo
    tendencia_7_28: Annotated[float, Field(strict=True, gt=0, le=100_001, allow_inf_nan=False)]
    dow_obj: Dia
    mes_obj: Mes
    es_feriado_obj: Bandera
    es_feriado: Bandera
    region: Literal["Costa", "Sierra", "Amazonía", "Insular", "No delimitada"]

    @model_validator(mode="after")
    def coherencia(self):
        if sum(getattr(self, c) for c in SERVICIOS) != self.n_emergencias:
            raise ValueError("n_emergencias debe ser igual a la suma de los conteos por servicio")
        return self


class Solicitud(Entrada):
    fecha: date

    @model_validator(mode="after")
    def calendario(self):
        objetivo = self.fecha + timedelta(days=HORIZONTE)
        if (self.fecha.isoweekday(), objetivo.isoweekday(), objetivo.month) != (
            self.dia_semana, self.dow_obj, self.mes_obj
        ):
            raise ValueError("fecha, dia_semana, dow_obj y mes_obj deben concordar a t+3")
        return self


class Salida(BaseModel):
    id_prediccion: str
    probabilidad: float | None
    decision: Literal["revisar_refuerzo_preventivo", "mantener_planificacion", "revision_manual_sin_datos"]
    version_modelo: str
    run_id: str | None
    respaldo: bool
    motivo_respaldo: str | None
    fecha_objetivo: date
    latencia_ms: float


def marco(filas):
    return pd.DataFrame(filas, columns=COLUMNAS_X)
