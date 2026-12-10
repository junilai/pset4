"""
Acceso a Snowflake para la operación del modelo (esquema ML).

Tablas (las crea `crear_tablas`, idempotente):
  ML.LOTES_SIMULACION  lotes de producción simulada (entradas + target diferido)
  ML.PREDICCIONES      cada predicción de la API: id, timestamp, entradas, salida, versión, latencia
  ML.SOLICITUDES       cada solicitud HTTP a la API: endpoint, código de estado, latencia
  ML.MONITOREO         métricas por lote (sistema, modelo, datos, deriva) en formato largo.
                       PASO = lote que se estaba procesando cuando se calculó la fila (el
                       desempeño del lote k se calcula en el paso k+1, cuando llega su target).
  ML.ALERTAS           alertas disparadas por monitoreo.yml
"""
from __future__ import annotations

import os

import pandas as pd

ESQUEMA = "ML"

DDL = {
    "PREDICCIONES": """
        ID_PREDICCION STRING NOT NULL, TS_PREDICCION TIMESTAMP_NTZ, ID_SOLICITUD STRING,
        ENDPOINT STRING, LOTE INTEGER, COD_CANTON STRING, FECHA DATE, FECHA_OBJETIVO DATE,
        ENTRADAS STRING, PROBABILIDAD FLOAT, UMBRAL FLOAT, DECISION STRING,
        MODELO_NOMBRE STRING, MODELO_VERSION INTEGER, MODELO_ALIAS STRING, RUN_ID STRING,
        RESPALDO BOOLEAN, MOTIVO_RESPALDO STRING, LATENCIA_MS FLOAT""",
    "SOLICITUDES": """
        ID_SOLICITUD STRING, TS TIMESTAMP_NTZ, METODO STRING, ENDPOINT STRING, LOTE INTEGER,
        CODIGO_HTTP INTEGER, N_REGISTROS INTEGER, LATENCIA_MS FLOAT""",
    "MONITOREO": """
        PASO INTEGER, LOTE INTEGER, PERIODO STRING, TIPO STRING, METRICA STRING, FEATURE STRING, VALOR FLOAT,
        UMBRAL FLOAT, NIVEL STRING, DETALLE STRING, MODELO_VERSION INTEGER, TS TIMESTAMP_NTZ""",
    "ALERTAS": """
        ID_ALERTA STRING, PASO INTEGER, LOTE INTEGER, PERIODO STRING, ALERTA STRING, METRICA STRING, FEATURE STRING,
        VALOR FLOAT, UMBRAL FLOAT, VENTANA STRING, SEVERIDAD STRING, DESTINATARIO STRING, ACCION STRING,
        DISPARA_REENTRENAMIENTO BOOLEAN, MODELO_VERSION INTEGER, TS TIMESTAMP_NTZ""",
}


def configurado() -> bool:
    return bool(os.environ.get("SNOWFLAKE_ACCOUNT")) and bool(os.environ.get("SNOWFLAKE_PASSWORD"))


def conectar():
    import snowflake.connector
    return snowflake.connector.connect(
        account=os.environ["SNOWFLAKE_ACCOUNT"],
        user=os.environ["SNOWFLAKE_USER"],
        password=os.environ["SNOWFLAKE_PASSWORD"],
        role=os.environ.get("SNOWFLAKE_ROLE"),
        warehouse=os.environ.get("SNOWFLAKE_WAREHOUSE"),
        database=os.environ.get("SNOWFLAKE_DATABASE", "ECU911"),
        schema=ESQUEMA,
        login_timeout=30,
        client_session_keep_alive=True,
        enable_server_session_keep_alive_auto_detection=False,
    )


def ejecutar(sql: str, con=None) -> None:
    propia = con is None
    con = con or conectar()
    try:
        con.cursor().execute(sql)
    finally:
        if propia:
            con.close()


def leer(sql: str, con=None) -> pd.DataFrame:
    propia = con is None
    con = con or conectar()
    try:
        cur = con.cursor()
        cur.execute(sql)
        df = cur.fetch_pandas_all()
        return df.rename(columns=str.lower)
    finally:
        if propia:
            con.close()


def escribir(df: pd.DataFrame, tabla: str, con=None, sobrescribir: bool = False) -> int:
    """Inserta df en ML.<tabla> (columnas en mayúsculas). Devuelve filas escritas."""
    from snowflake.connector.pandas_tools import write_pandas
    if df.empty:
        return 0
    propia = con is None
    con = con or conectar()
    try:
        datos = df.rename(columns=str.upper)
        ok, _, n, _ = write_pandas(con, datos, tabla.upper(), schema=ESQUEMA, quote_identifiers=False,
                                   auto_create_table=tabla.upper() not in DDL, overwrite=sobrescribir,
                                   use_logical_type=True)
        if not ok:
            raise RuntimeError(f"write_pandas falló en {tabla}")
        return int(n)
    finally:
        if propia:
            con.close()


def crear_tablas(con=None) -> None:
    propia = con is None
    con = con or conectar()
    try:
        for tabla, cols in DDL.items():
            con.cursor().execute(f"CREATE TABLE IF NOT EXISTS {ESQUEMA}.{tabla} ({cols})")
    finally:
        if propia:
            con.close()
