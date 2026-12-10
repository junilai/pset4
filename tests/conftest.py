"""Configuración común: la API usa la copia local del modelo (sin MLflow) y registra en CSV."""
import json
import os
import sys
from pathlib import Path

import pandas as pd
import pytest

RAIZ = Path(__file__).resolve().parents[1]
FIXTURES = RAIZ / "tests" / "fixtures"
sys.path.insert(0, str(RAIZ))

# Antes de importar la API: modelo local, sin Snowflake, token conocido
os.environ.setdefault("MODELO_URI", str(FIXTURES / "modelo"))
os.environ["REGISTRO_DESTINO"] = "csv"
os.environ.setdefault("REGISTRO_DIR", str(RAIZ / ".pytest_registro"))
os.environ["ADMIN_TOKEN"] = "token-de-prueba"
os.environ["MODO_RESPALDO"] = "false"
os.environ["MODELO_TTL_SEG"] = "3600"


@pytest.fixture(scope="session")
def muestra() -> pd.DataFrame:
    return pd.read_parquet(FIXTURES / "test_t3.parquet")


@pytest.fixture(scope="session")
def metadata() -> dict:
    return json.loads((FIXTURES / "modelo" / "metadata_registro.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def cliente():
    from fastapi.testclient import TestClient
    from api.main import app
    with TestClient(app) as c:
        yield c


def a_payload(fila: pd.Series) -> dict:
    """Una fila de la muestra -> cuerpo JSON de /predecir."""
    from api.esquemas import COLUMNAS_MODELO
    d = {}
    for c in COLUMNAS_MODELO:
        v = fila[c]
        if pd.isna(v):
            d[c] = None
        elif c in ("es_feriado", "es_feriado_t3", "es_fin_de_semana_obj"):
            d[c] = bool(v)
        elif c in ("dia_semana", "dia_semana_obj", "mes_obj", "n_emergencias"):
            d[c] = int(v)
        elif c in ("cod_canton", "region"):
            d[c] = str(v)
        else:
            d[c] = float(v)
    d["fecha"] = str(pd.Timestamp(fila["fecha"]).date())
    return d


@pytest.fixture(scope="session")
def payload(muestra) -> dict:
    return a_payload(muestra.iloc[0])
