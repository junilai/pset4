"""Acceso a Snowflake y al log de sistema de la API para el flow `monitoreo` (capa fina, sin lógica).

No usa src.simulacion para no arrastrar mlflow/sklearn al contenedor de Kestra.
Las pruebas sustituyen esta clase por un fake con la misma interfaz.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

import pandas as pd

from src.reentrenar import DDL_REENTRENAMIENTOS, registrar_reentrenamiento_sf

ESQUEMA = "ECU911.PRODUCCION"
RAIZ = Path(__file__).resolve().parents[1]
DDL = {
    "MONITOREO": "LOTE_ID VARCHAR, H NUMBER, TIPO VARCHAR, METRICA VARCHAR, FEATURE VARCHAR, "
                 "VALOR FLOAT, TS TIMESTAMP_NTZ",
    "ALERTAS": "METRICA VARCHAR, UMBRAL FLOAT, VENTANA VARCHAR, SEVERIDAD VARCHAR, QUIEN_RECIBE VARCHAR, "
               "ACCION VARCHAR, LOTE_ID VARCHAR, H NUMBER, FEATURE VARCHAR, VALOR FLOAT, DISPARADA BOOLEAN, "
               "TS TIMESTAMP_NTZ",
    "REENTRENAMIENTOS": DDL_REENTRENAMIENTOS,
    # La escribe src.simulacion (evaluar) solo cuando hay lotes maduros; en los primeros lotes aún no
    # existe y el monitoreo la lee igual. Mismo DDL que IOSnowflake._ddl("EVALUACION") (lo verifica un test).
    "EVALUACION": "LOTE_ID VARCHAR, H NUMBER, COD_CANTON VARCHAR, FECHA DATE, FECHA_OBJ DATE, "
                  "ID_PREDICCION VARCHAR, PROBABILIDAD FLOAT, DECISION VARCHAR, RESPALDO BOOLEAN, "
                  "VERSION_MODELO VARCHAR, RUN_ID VARCHAR, N_OBJ NUMBER, Y NUMBER, PROB_REGLA FLOAT, "
                  "DECISION_REGLA VARCHAR",
}


def _conectar():
    import snowflake.connector
    try:
        from dotenv import load_dotenv
        load_dotenv(RAIZ / ".env")
    except ImportError:
        pass
    return snowflake.connector.connect(
        account=os.environ["SNOWFLAKE_ACCOUNT"], user=os.environ["SNOWFLAKE_USER"],
        password=os.environ["SNOWFLAKE_PASSWORD"], role=os.getenv("SNOWFLAKE_ROLE"),
        warehouse=os.getenv("SNOWFLAKE_WAREHOUSE"), database=os.getenv("SNOWFLAKE_DATABASE", "ECU911"))


class IOMonitoreo:
    def __init__(self, conexion: Callable[[], object] = _conectar):
        self._conexion = conexion

    def consultar(self, sql: str, params: tuple = ()) -> pd.DataFrame:
        con = self._conexion()
        try:
            cur = con.cursor()
            cur.execute(sql, params)
            df = cur.fetch_pandas_all()
        finally:
            con.close()
        df.columns = [c.lower() for c in df.columns]
        for c in ("fecha", "fecha_obj"):
            if c in df:
                df[c] = pd.to_datetime(df[c])
        return df

    def _ejecutar(self, sql: str, params: tuple = ()) -> None:
        con = self._conexion()
        try:
            con.cursor().execute(sql, params)
        finally:
            con.close()

    def asegurar_tablas(self) -> None:
        for tabla, ddl in DDL.items():
            self._ejecutar(f"CREATE TABLE IF NOT EXISTS {ESQUEMA}.{tabla} ({ddl})")

    # --- lecturas ---------------------------------------------------------------------------------
    def leer_lote(self, lote_id: str, h: int) -> pd.DataFrame:
        return self.consultar(f"SELECT * FROM {ESQUEMA}.LOTES WHERE LOTE_ID = %s AND H = %s", (lote_id, h))

    def leer_predicciones(self, lote_id: str, h: int) -> pd.DataFrame:
        return self.consultar(
            f"SELECT e.COD_CANTON, e.FECHA, p.PROBABILIDAD, p.DECISION "
            f"FROM {ESQUEMA}.LOTES_ENVIOS e JOIN {ESQUEMA}.PREDICCIONES p ON p.ID_PREDICCION = e.ID_PREDICCION "
            f"WHERE e.LOTE_ID = %s AND e.H = %s", (lote_id, h))

    def lotes_evaluados(self, h: int) -> list[str]:
        df = self.consultar(f"SELECT DISTINCT LOTE_ID FROM {ESQUEMA}.EVALUACION WHERE H = %s", (h,))
        return sorted(df["lote_id"].tolist())

    def lotes_con_desempeno(self, h: int) -> list[str]:
        df = self.consultar(f"SELECT DISTINCT LOTE_ID FROM {ESQUEMA}.MONITOREO WHERE H = %s AND TIPO = 'desempeno'", (h,))
        return df["lote_id"].tolist()

    def leer_evaluacion(self, lote_id: str, h: int) -> pd.DataFrame:
        return self.consultar(f"SELECT * FROM {ESQUEMA}.EVALUACION WHERE LOTE_ID = %s AND H = %s", (lote_id, h))

    def historial_pr_auc(self, h: int) -> pd.DataFrame:
        return self.consultar(f"SELECT LOTE_ID, H, TIPO, METRICA, FEATURE, VALOR FROM {ESQUEMA}.MONITOREO "
                              f"WHERE H = %s AND TIPO = 'desempeno' AND METRICA = 'pr_auc'", (h,))

    def historial_disparo(self, h: int) -> pd.DataFrame:
        """Para `debe_reentrenar`: desempeño de los lotes madurados + marca de lote procesado (datos/filas)."""
        return self.consultar(f"SELECT LOTE_ID, H, TIPO, METRICA, FEATURE, VALOR FROM {ESQUEMA}.MONITOREO "
                              f"WHERE H = %s AND (TIPO = 'desempeno' OR (TIPO = 'datos' AND METRICA = 'filas'))",
                              (h,))

    def leer_reentrenamientos(self, h: int) -> pd.DataFrame:
        return self.consultar(f"SELECT * FROM {ESQUEMA}.REENTRENAMIENTOS WHERE H = %s ORDER BY TS", (h,))

    def registrar_reentrenamiento(self, fila: dict) -> None:
        registrar_reentrenamiento_sf(self._conexion, fila)

    # --- escrituras idempotentes ------------------------------------------------------------------
    def _escribir(self, df: pd.DataFrame, tabla: str) -> None:
        from snowflake.connector.pandas_tools import write_pandas
        out = df.copy()
        out.columns = [c.upper() for c in out.columns]
        con = self._conexion()
        try:
            # use_logical_type: sin él, el TS (TIMESTAMP_NTZ) se interpreta en otra unidad y queda en el año ~56 millones.
            write_pandas(con, out, tabla, database="ECU911", schema="PRODUCCION", quote_identifiers=False,
                         use_logical_type=True)
        finally:
            con.close()

    def reemplazar_monitoreo(self, df: pd.DataFrame) -> None:
        """Clave (lote_id, h, tipo, metrica, feature): se borra por (lote_id, h, tipo) y se reinserta,
        porque cada ejecución regenera el conjunto completo de métricas de ese tipo."""
        for (lote, h, tipo), _ in df.groupby(["lote_id", "h", "tipo"]):
            self._ejecutar(f"DELETE FROM {ESQUEMA}.MONITOREO WHERE LOTE_ID = %s AND H = %s AND TIPO = %s",
                           (lote, int(h), tipo))
        if len(df):
            self._escribir(df, "MONITOREO")

    def reemplazar_alertas(self, df: pd.DataFrame) -> None:
        for (lote, h), g in df.groupby(["lote_id", "h"]):
            metricas = sorted(g["metrica"].unique())
            marcas = ", ".join(["%s"] * len(metricas))
            self._ejecutar(f"DELETE FROM {ESQUEMA}.ALERTAS WHERE LOTE_ID = %s AND H = %s AND METRICA IN ({marcas})",
                           (lote, int(h), *metricas))
        if len(df):
            self._escribir(df, "ALERTAS")


def leer_log_sistema(lote_id: str, url_api: str | None = None) -> pd.DataFrame:
    """Solicitudes del lote según el log de la API (GET /sistema/{lote_id}). Vacío si la API no responde."""
    import requests
    url = (url_api or os.getenv("URL_API", "http://localhost:8000")).rstrip("/")
    try:
        r = requests.get(f"{url}/sistema/{lote_id}", timeout=15)
        r.raise_for_status()
        return pd.DataFrame(r.json())
    except Exception as exc:
        print(f"WARN no se pudo leer el log de sistema de la API: {exc}")
        return pd.DataFrame()
