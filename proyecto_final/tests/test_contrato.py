"""Contrato de entrada de la API: esquema Pydantic alineado con la firma del modelo."""
import pytest
from pydantic import ValidationError

from api.esquemas import Observacion, SolicitudPrediccion
from src.datos import COLUMNAS_X


def obs_valida(**cambios) -> dict:
    base = {
        "cod_canton": "0101", "dia_semana": 3, "n_emergencias": 40,
        "n_seguridad_ciudadana": 10, "n_gestion_sanitaria": 5, "n_transito_movilidad": 5,
        "n_servicios_municipales": 5, "n_gestion_siniestros": 5, "n_servicio_militar": 0,
        "n_gestion_riesgos": 5, "n_sin_servicio": 5,
        "lag_1d": 38, "lag_7d": 41, "lag_14d": 39, "lag_28d": 40,
        "media_prev_7d": 40.5, "media_prev_28d": 39.2, "prom_4_mismo_dia": 40.0,
        "tendencia_7_28": 1.03, "dow_obj": 6, "mes_obj": 5,
        "es_feriado_obj": 0, "es_feriado": 0, "region": "Sierra",
    }
    base.update(cambios)
    return base


def test_esquema_coincide_con_firma():
    # La comparación con la firma del modelo registrado se agrega en la Task 5.
    assert list(Observacion.model_fields) == list(COLUMNAS_X)


def test_observacion_valida_se_acepta():
    assert Observacion(**obs_valida()).cod_canton == "0101"


@pytest.mark.parametrize("cambios", [
    {"cod_canton": "9999"}, {"region": "Marte"}, {"dia_semana": 0}, {"dow_obj": 8},
    {"mes_obj": 13}, {"es_feriado": 2}, {"n_emergencias": -1}, {"tendencia_7_28": 0},
    {"lag_1d": "mucho"}, {"extra_col": 1},
])
def test_observacion_invalida_se_rechaza(cambios):
    with pytest.raises(ValidationError):
        Observacion(**obs_valida(**cambios))


def test_solicitud_limites():
    with pytest.raises(ValidationError):
        SolicitudPrediccion(horizonte=5, observaciones=[obs_valida()])
    with pytest.raises(ValidationError):
        SolicitudPrediccion(horizonte=3, observaciones=[])
    assert SolicitudPrediccion(horizonte=7, observaciones=[obs_valida()]).lote_id is None
