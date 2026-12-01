"""Conecta con el rol de operación y sincroniza el outbox sin duplicar IDs."""
import json
import os
import re

import pandas as pd

from src.datos import COLUMNAS_OBT, _tipar
from src.politica import GOLD

DESTINOS = {"predicciones": "PREDICCIONES", "monitoreo": "MONITOREO", "alertas": "ALERTAS",
            "reentrenamientos": "REENTRENAMIENTOS", "http": "SOLICITUDES", "control": "CONTROL"}


def objeto(variable, default):
    value = os.getenv(variable, default)
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*){0,2}", value):
        raise ValueError(f"Identificador de Snowflake inválido en {variable}")
    return value.upper()


def conectar():
    import snowflake.connector
    return snowflake.connector.connect(
        account=os.environ["SNOWFLAKE_ACCOUNT"],
        user=os.environ.get("SNOWFLAKE_OPS_USER") or os.environ["SNOWFLAKE_USER"],
        password=os.environ.get("SNOWFLAKE_OPS_PASSWORD") or os.environ["SNOWFLAKE_PASSWORD"],
        role=os.environ.get("SNOWFLAKE_OPS_ROLE") or os.environ["SNOWFLAKE_ROLE"],
        warehouse=os.environ["SNOWFLAKE_WAREHOUSE"],
        login_timeout=15, network_timeout=60, autocommit=False,
    )


def leer_obt(inicio, fin, *, predictores=False):
    """Consulta hasta el corte. En la fase de predicción evita seleccionar el target futuro."""
    tabla = objeto("SNOWFLAKE_OBT", "ECU911.OBT.OBT_EMERGENCIAS_CANTON_DIA")
    columnas = [c for c in COLUMNAS_OBT if not predictores or not c.startswith("obj_")]
    with conectar() as con, con.cursor() as cur:
        cur.execute(f"SELECT {', '.join(columnas)} FROM {tabla} WHERE fecha BETWEEN %s AND %s "
                    "ORDER BY cod_canton,fecha", (inicio, fin))
        df = cur.fetch_pandas_all()
    if df is None or df.empty:
        raise ValueError(f"No hay filas OBT para {inicio} a {fin}")
    df.columns = df.columns.str.lower()
    return _tipar(df)


def sincronizar(almacen):
    schema = objeto("SNOWFLAKE_OPS_SCHEMA", "ECU911.OPERACION")
    counts = {}
    with conectar() as con, con.cursor() as cur:
        for tipo, tabla in DESTINOS.items():
            dest = f"{schema}.{tabla}"
            total = 0
            while rows := almacen.pendientes(tipo):
                body = "[" + ",".join(json.dumps({"id": key, "fila": json.loads(value)})
                                      for key, value in rows) + "]"
                cur.execute(
                    f"MERGE INTO {dest} d USING (SELECT value:id::STRING id, value:fila payload "
                    "FROM TABLE(FLATTEN(INPUT => PARSE_JSON(%s)))) s ON d.id=s.id "
                    "WHEN MATCHED THEN UPDATE SET payload=s.payload "
                    "WHEN NOT MATCHED THEN INSERT (id,payload) VALUES (s.id,s.payload)", (body,)
                )
                con.commit()
                almacen.confirmar(tipo, rows)
                total += len(rows)
            counts[tipo] = total
    return counts


def descargar_evidencia():
    """Exporta la versión confirmada en Snowflake, ordenada por ID estable."""
    schema = objeto("SNOWFLAKE_OPS_SCHEMA", "ECU911.OPERACION")
    with conectar() as con, con.cursor() as cur:
        for tipo, tabla in DESTINOS.items():
            cur.execute(f"SELECT TO_JSON(PAYLOAD) FROM {schema}.{tabla} ORDER BY ID")
            yield tipo, [json.loads(r[0]) for r in cur]
