"""Lecturas de lotes con reintentos y escritura ante fallos del stage de Snowflake."""
from contextlib import closing
import logging
import os
from time import sleep

import pandas as pd

log = logging.getLogger(__name__)
SCHEMA_PRODUCCION = os.getenv("SNOWFLAKE_SCHEMA_PRODUCCION", "PRODUCCION")
if SCHEMA_PRODUCCION not in {"PRODUCCION", "PRODUCCION_PRUEBA"}:
    raise ValueError(f"Esquema de operación no reconocido: {SCHEMA_PRODUCCION}")
ESQUEMA = f"ECU911.{SCHEMA_PRODUCCION}"


def leer_dataframe(conexion, sql: str, params: tuple = ()) -> pd.DataFrame:
    """Repite una lectura si la descarga del resultado falla en el almacenamiento externo."""
    from snowflake.connector.errors import InterfaceError

    for pausa in (0, 1, 3):
        sleep(pausa)
        with closing(conexion()) as con:
            cur = con.cursor()
            cur.execute(sql, params)
            try:
                df = cur.fetch_pandas_all()
            except InterfaceError as exc:
                if pausa == 3 or exc.errno != 252005 or "get chunk data" not in str(exc):
                    raise
                log.warning("Falló la descarga del resultado de Snowflake; se reintentará la lectura")
                continue
        df.columns = [c.lower() for c in df.columns]
        for columna in ("fecha", "fecha_obj"):
            if columna in df:
                df[columna] = pd.to_datetime(df[columna])
        return df


def escribir_dataframe(con, df: pd.DataFrame, tabla: str, **opciones) -> None:
    """Si el PUT falla por desfase de reloj, inserta las mismas filas sin pasar por el stage."""
    from snowflake.connector.errors import OperationalError
    from snowflake.connector.pandas_tools import write_pandas

    try:
        write_pandas(con, df, tabla, database="ECU911", schema=SCHEMA_PRODUCCION,
                     quote_identifiers=False, **opciones)
        return
    except OperationalError as exc:
        if "Failed to upload files" not in str(exc) or "RequestTimeTooSkewed" not in str(exc):
            raise
        log.warning("El stage de Snowflake rechazó el PUT por desfase de reloj; se usará INSERT")
    columnas = ", ".join(df.columns)
    marcas = ", ".join(["%s"] * len(df.columns))
    sql = f"INSERT INTO {ESQUEMA}.{tabla} ({columnas}) VALUES ({marcas})"
    con.autocommit(False)
    try:
        cur = con.cursor()
        for inicio in range(0, len(df), 500):
            bloque = df.iloc[inicio:inicio + 500].astype(object)
            bloque = bloque.where(bloque.notna(), None)
            filas = [
                tuple(v.to_pydatetime() if isinstance(v, pd.Timestamp) else v for v in fila)
                for fila in bloque.itertuples(index=False, name=None)
            ]
            cur.executemany(sql, filas)
        con.commit()
    except Exception:
        con.rollback()
        raise
