"""Simulación de producción: enviar cada lote a la API y evaluar los lotes cuyo target ya llegó.

Separación: la lógica pura (bloques, emparejado, madurez, unión) recibe DataFrames y callables;
la E/S (Snowflake, HTTP) vive en `IOSnowflake` y `enviar_http`, que las pruebas reemplazan por fakes.

Decisiones:
- Clave de unión predicción <-> target. La API registra `entradas` (las 24 features) pero no la
  fecha, y varias filas pueden compartir features. `/predecir` responde en el mismo orden que
  la solicitud, así que `procesar_lote` empareja por posición cada fila enviada con el
  `id_prediccion` devuelto y escribe el mapa en `ECU911.PRODUCCION.LOTES_ENVIOS`
  (lote_id, h, cod_canton, fecha, fecha_obj, id_prediccion). Si un bloque falla (4xx/5xx/red)
  no se registra su mapeo y se sigue con el siguiente.
- Madurez (todo o nada, por horizonte): "hoy" simulado = máximo `fecha` (t) de `hasta_lote`;
  el lote j entra a la evaluación del horizonte h solo si TODAS sus filas de LOTES_TARGET
  cumplen `fecha_obj <= hoy`. Lotes sin filas de target (noviembre no publicado) nunca entran.
  LOTES_TARGET solo trae las filas publicadas, así que además se exige que la fecha_obj máxima
  de TODAS las filas del lote (tabla LOTES) sea <= hoy: un lote con parte del target fuera de los
  datos (fin de la simulación) no entra con las filas que sí tienen target.
- `y` usa el P90 fijo del período de entrenamiento (`etiquetar_produccion`); `decision_regla`
  es la regla de negocio (prom_4_mismo_dia > P90) sobre las mismas filas.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from src.datos import COLUMNAS_X
from src.lotes import etiquetar_produccion
from src.produccion import cargar_p90, regla_respaldo

RAIZ = Path(__file__).resolve().parents[1]
RUTA_P90 = RAIZ / "api" / "p90_entrenamiento.csv"
ESQUEMA = "ECU911.PRODUCCION"
COLS_ENVIO = ["lote_id", "h", "cod_canton", "fecha", "fecha_obj", "id_prediccion"]
COLS_EVAL = ["lote_id", "h", "cod_canton", "fecha", "fecha_obj", "id_prediccion", "probabilidad",
             "decision", "respaldo", "version_modelo", "run_id", "n_obj", "y",
             "prob_regla", "decision_regla"]
ENTERAS = {"dia_semana", "dow_obj", "mes_obj", "es_feriado_obj", "es_feriado"}
TIMEOUT_S = 120


# ---------------------------------------------------------------------------
# Lógica pura
# ---------------------------------------------------------------------------
def a_observaciones(df: pd.DataFrame) -> list[dict]:
    """Filas -> dicts con los tipos del esquema de la API (enteros como int, cantón str,
    NaN como None para que la API lo rechace con un 422 en vez de enviar JSON inválido)."""
    obs = []
    for fila in df[COLUMNAS_X].to_dict("records"):
        o = {}
        for c in COLUMNAS_X:
            v = fila[c]
            if c in ("cod_canton", "region"):
                o[c] = str(v)
            elif v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA:
                o[c] = None
            elif c in ENTERAS:
                o[c] = int(v)
            else:
                o[c] = float(v)
        obs.append(o)
    return obs


def dividir_bloques(df: pd.DataFrame, bloque: int) -> list[pd.DataFrame]:
    return [df.iloc[i:i + bloque] for i in range(0, len(df), bloque)]


def emparejar(filas: pd.DataFrame, predicciones: list[dict], lote_id: str, h: int) -> pd.DataFrame:
    """Une por posición las filas enviadas con las predicciones devueltas (mismo orden)."""
    if len(filas) != len(predicciones):
        raise ValueError(f"la API devolvió {len(predicciones)} predicciones para {len(filas)} filas")
    out = filas[["cod_canton", "fecha", "fecha_obj"]].reset_index(drop=True).copy()
    out["cod_canton"] = out["cod_canton"].astype(str)
    out["id_prediccion"] = [p["id_prediccion"] for p in predicciones]
    out.insert(0, "h", h)
    out.insert(0, "lote_id", lote_id)
    return out[COLS_ENVIO]


def seleccionar_lotes_maduros(targets: pd.DataFrame, hasta_lote: str, h: int,
                              hoy: pd.Timestamp | None = None,
                              esperado: pd.Series | None = None) -> list[str]:
    """Lotes <= hasta_lote cuyas filas de target (horizonte h) tienen todas fecha_obj <= hoy.
    hoy = máximo `fecha` de `hasta_lote` (si no se pasa). Sin filas de target: no entra.
    `esperado` (lote_id -> fecha_obj máxima de todas las filas del lote en LOTES): si se da, el
    lote también debe cumplirla, para no evaluar un lote con target publicado solo en parte."""
    t = targets[(targets["h"] == h) & (targets["lote_id"] <= hasta_lote)]
    if t.empty:
        return []
    if hoy is None:
        propios = t.loc[t["lote_id"] == hasta_lote, "fecha"]
        if propios.empty:
            return []
        hoy = propios.max()
    max_obj = t.groupby("lote_id")["fecha_obj"].max()
    if esperado is not None:
        esp = pd.to_datetime(pd.Series(esperado)).reindex(max_obj.index)
        max_obj = pd.concat([pd.to_datetime(max_obj), esp], axis=1).max(axis=1)
    return sorted(max_obj[max_obj <= pd.Timestamp(hoy)].index.tolist())


def unir_evaluacion(envios_pred: pd.DataFrame, targets: pd.DataFrame, features: pd.DataFrame,
                    df_p90: pd.DataFrame, h: int) -> pd.DataFrame:
    """Predicciones + target revelado + etiqueta (P90 fijo) + decisión de la regla de negocio."""
    if envios_pred.empty:
        return pd.DataFrame(columns=COLS_EVAL)
    clave = ["lote_id", "h", "cod_canton", "fecha"]
    t = targets[clave + ["n_obj"]].copy()
    for d in (envios_pred, t, features):
        d["cod_canton"] = d["cod_canton"].astype(str)
    base = envios_pred.merge(t, on=clave, how="inner")
    base = base.merge(features[clave + ["dow_obj", "prom_4_mismo_dia"]], on=clave, how="left")
    if base.empty:
        return pd.DataFrame(columns=COLS_EVAL)
    base["y"] = etiquetar_produccion(base.rename(columns={"dow_obj": "dow_obj"}), df_p90, h)
    regla = regla_respaldo(base, df_p90, h)
    base["prob_regla"] = regla["probabilidad"].to_numpy()
    base["decision_regla"] = regla["decision"].to_numpy()
    return base[COLS_EVAL].sort_values(["lote_id", "fecha", "cod_canton"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# E/S
# ---------------------------------------------------------------------------
def enviar_http(url: str, h: int, lote_id: str, observaciones: list[dict]) -> tuple[int, dict]:
    import requests
    r = requests.post(f"{url.rstrip('/')}/predecir", timeout=TIMEOUT_S,
                      json={"horizonte": h, "observaciones": observaciones, "lote_id": lote_id})
    try:
        cuerpo = r.json()
    except ValueError:
        cuerpo = {"detail": r.text[:500]}
    return r.status_code, cuerpo


def _conectar():
    import snowflake.connector
    from dotenv import load_dotenv
    load_dotenv(RAIZ / ".env")
    return snowflake.connector.connect(
        account=os.environ["SNOWFLAKE_ACCOUNT"], user=os.environ["SNOWFLAKE_USER"],
        password=os.environ["SNOWFLAKE_PASSWORD"], role=os.getenv("SNOWFLAKE_ROLE"),
        warehouse=os.getenv("SNOWFLAKE_WAREHOUSE"), database=os.getenv("SNOWFLAKE_DATABASE", "ECU911"))


class IOSnowflake:
    """Acceso a las tablas de ECU911.PRODUCCION (las pruebas lo sustituyen por un fake)."""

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

    def leer_predicciones_resumen(self) -> pd.DataFrame:
        """Columnas lote_id, h, latencia_ms, respaldo, version_modelo de PREDICCIONES (solo lectura)."""
        return self.consultar(f"SELECT LOTE_ID, HORIZONTE AS H, LATENCIA_MS, RESPALDO, VERSION_MODELO "
                              f"FROM {ESQUEMA}.PREDICCIONES WHERE LOTE_ID IS NOT NULL")

    def leer_evaluacion_conteos(self) -> pd.DataFrame:
        return self.consultar(f"SELECT LOTE_ID, H, COUNT(*) AS FILAS_EVALUADAS, SUM(Y) AS POSITIVOS "
                              f"FROM {ESQUEMA}.EVALUACION GROUP BY LOTE_ID, H")

    def leer_envios_conteos(self) -> pd.DataFrame:
        return self.consultar(f"SELECT LOTE_ID, H, COUNT(*) AS ENVIADAS "
                              f"FROM {ESQUEMA}.LOTES_ENVIOS GROUP BY LOTE_ID, H")

    def _ejecutar(self, sql: str, params: tuple = ()) -> None:
        con = self._conexion()
        try:
            con.cursor().execute(sql, params)
        finally:
            con.close()

    def _escribir(self, df: pd.DataFrame, tabla: str) -> None:
        from snowflake.connector.pandas_tools import write_pandas
        out = df.copy()
        for c in ("fecha", "fecha_obj"):
            if c in out:
                out[c] = pd.to_datetime(out[c]).dt.date
        out.columns = [c.upper() for c in out.columns]
        con = self._conexion()
        try:
            con.cursor().execute(f"CREATE TABLE IF NOT EXISTS {ESQUEMA}.{tabla} "
                                 f"({self._ddl(tabla)})")
            write_pandas(con, out, tabla, database="ECU911", schema="PRODUCCION",
                         quote_identifiers=False)
        finally:
            con.close()

    @staticmethod
    def _ddl(tabla: str) -> str:
        base = ("LOTE_ID VARCHAR, H NUMBER, COD_CANTON VARCHAR, FECHA DATE, FECHA_OBJ DATE, "
                "ID_PREDICCION VARCHAR")
        if tabla == "LOTES_ENVIOS":
            return base
        return (base + ", PROBABILIDAD FLOAT, DECISION VARCHAR, RESPALDO BOOLEAN, VERSION_MODELO VARCHAR, "
                "RUN_ID VARCHAR, N_OBJ NUMBER, Y NUMBER, PROB_REGLA FLOAT, DECISION_REGLA VARCHAR")

    def leer_lote(self, lote_id: str, h: int) -> pd.DataFrame:
        return self.consultar(f"SELECT * FROM {ESQUEMA}.LOTES WHERE LOTE_ID = %s AND H = %s "
                              "ORDER BY COD_CANTON, FECHA", (lote_id, h))

    def borrar_envios(self, lote_id: str, h: int) -> None:
        self._ejecutar(f"CREATE TABLE IF NOT EXISTS {ESQUEMA}.LOTES_ENVIOS ({self._ddl('LOTES_ENVIOS')})")
        self._ejecutar(f"DELETE FROM {ESQUEMA}.LOTES_ENVIOS WHERE LOTE_ID = %s AND H = %s", (lote_id, h))

    def guardar_envios(self, df: pd.DataFrame) -> None:
        self._escribir(df, "LOTES_ENVIOS")

    def leer_targets(self, h: int, hasta_lote: str) -> pd.DataFrame:
        return self.consultar(f"SELECT * FROM {ESQUEMA}.LOTES_TARGET WHERE H = %s AND LOTE_ID <= %s",
                              (h, hasta_lote))

    def leer_fecha_obj_max(self, h: int, hasta_lote: str) -> pd.Series:
        """lote_id -> fecha_obj máxima de todas sus filas en LOTES (publicadas o no en LOTES_TARGET)."""
        df = self.consultar(f"SELECT LOTE_ID, MAX(FECHA_OBJ) AS fecha_obj FROM {ESQUEMA}.LOTES "
                            f"WHERE H = %s AND LOTE_ID <= %s GROUP BY LOTE_ID", (h, hasta_lote))
        return df.set_index("lote_id")["fecha_obj"]

    def fecha_lote(self, lote_id: str, h: int) -> pd.Timestamp:
        df = self.consultar(f"SELECT MAX(FECHA) AS fecha FROM {ESQUEMA}.LOTES WHERE LOTE_ID = %s AND H = %s",
                            (lote_id, h))
        return df["fecha"].iloc[0]

    def leer_envios_predicciones(self, lotes: list[str], h: int) -> pd.DataFrame:
        marcas = ", ".join(["%s"] * len(lotes))
        return self.consultar(
            f"SELECT e.LOTE_ID, e.H, e.COD_CANTON, e.FECHA, e.FECHA_OBJ, e.ID_PREDICCION, "
            f"p.PROBABILIDAD, p.DECISION, p.RESPALDO, p.VERSION_MODELO, p.RUN_ID "
            f"FROM {ESQUEMA}.LOTES_ENVIOS e JOIN {ESQUEMA}.PREDICCIONES p "
            f"ON p.ID_PREDICCION = e.ID_PREDICCION WHERE e.H = %s AND e.LOTE_ID IN ({marcas})",
            (h, *lotes))

    def leer_features(self, lotes: list[str], h: int) -> pd.DataFrame:
        marcas = ", ".join(["%s"] * len(lotes))
        return self.consultar(f"SELECT LOTE_ID, H, COD_CANTON, FECHA, DOW_OBJ, PROM_4_MISMO_DIA "
                              f"FROM {ESQUEMA}.LOTES WHERE H = %s AND LOTE_ID IN ({marcas})", (h, *lotes))

    def reemplazar_evaluacion(self, df: pd.DataFrame, lotes: list[str], h: int) -> None:
        self._ejecutar(f"CREATE TABLE IF NOT EXISTS {ESQUEMA}.EVALUACION ({self._ddl('EVALUACION')})")
        if lotes:
            marcas = ", ".join(["%s"] * len(lotes))
            self._ejecutar(f"DELETE FROM {ESQUEMA}.EVALUACION WHERE H = %s AND LOTE_ID IN ({marcas})",
                           (h, *lotes))
        if len(df):
            self._escribir(df, "EVALUACION")


# ---------------------------------------------------------------------------
# Orquestación
# ---------------------------------------------------------------------------
def procesar_lote(lote_id: str, h: int, url_api: str | None = None, bloque: int = 1000, *,
                  io=None, enviar=enviar_http) -> dict:
    """Lee el lote, lo envía a /predecir en bloques y guarda el mapa fila -> id_prediccion.
    Un bloque con error (HTTP != 200 o excepción de red) se registra y se sigue con el siguiente."""
    url_api = url_api or os.getenv("URL_API", "http://localhost:8000")
    io = io or IOSnowflake()
    lote = io.leer_lote(lote_id, h).reset_index(drop=True)
    io.borrar_envios(lote_id, h)
    errores, enviadas, latencias = [], 0, []
    bloques = dividir_bloques(lote, bloque)
    for i, filas in enumerate(bloques):
        t0 = time.perf_counter()
        try:
            status, cuerpo = enviar(url_api, h, lote_id, a_observaciones(filas))
        except Exception as exc:  # noqa: BLE001 - red caída, timeout...
            status, cuerpo = 0, {"detail": f"{type(exc).__name__}: {exc}"}
        latencias.append(round((time.perf_counter() - t0) * 1000, 1))
        if status != 200:
            errores.append({"bloque": i, "status": status, "filas": len(filas),
                            "detalle": str(cuerpo.get("detail", cuerpo))[:300]})
            continue
        try:
            io.guardar_envios(emparejar(filas, cuerpo["predicciones"], lote_id, h))
            enviadas += len(filas)
        except Exception as exc:  # noqa: BLE001 - respuesta inconsistente
            errores.append({"bloque": i, "status": status, "filas": len(filas),
                            "detalle": f"respuesta inválida: {exc}"})
    return {"lote_id": lote_id, "h": h, "filas": len(lote), "bloques": len(bloques),
            "enviadas": enviadas, "errores": errores, "latencia_ms_bloques": latencias}


def evaluar_lotes_maduros(hasta_lote: str, h: int, *, io=None,
                          df_p90: pd.DataFrame | None = None) -> pd.DataFrame:
    """Une predicciones con el target revelado de los lotes maduros (ver docstring del módulo),
    escribe el resultado en EVALUACION (borra antes los (lote_id, h) afectados) y lo devuelve."""
    io = io or IOSnowflake()
    df_p90 = cargar_p90(RUTA_P90) if df_p90 is None else df_p90
    targets = io.leer_targets(h, hasta_lote)
    hoy = io.fecha_lote(hasta_lote, h) if hasattr(io, "fecha_lote") else None
    lotes = seleccionar_lotes_maduros(targets, hasta_lote, h, hoy=hoy,
                                      esperado=io.leer_fecha_obj_max(h, hasta_lote))
    if not lotes:
        return pd.DataFrame(columns=COLS_EVAL)
    maduros = targets[targets["lote_id"].isin(lotes)]
    envios_pred = io.leer_envios_predicciones(lotes, h)
    features = io.leer_features(lotes, h) if len(envios_pred) else pd.DataFrame()
    out = unir_evaluacion(envios_pred, maduros, features, df_p90, h)
    io.reemplazar_evaluacion(out, lotes, h)
    return out


def resumir_predicciones(pred: pd.DataFrame) -> pd.DataFrame:
    """Por (lote_id, h): predicciones, latencia p50/p95 por solicitud (ms), tasa de respaldo y versiones."""
    if pred.empty:
        return pd.DataFrame(columns=["lote_id", "h", "predicciones", "lat_ms_p50", "lat_ms_p95",
                                     "tasa_respaldo", "versiones"])
    g = pred.groupby(["lote_id", "h"])
    return pd.DataFrame({
        "predicciones": g.size(),
        "lat_ms_p50": g["latencia_ms"].median(),
        "lat_ms_p95": g["latencia_ms"].quantile(0.95),
        "tasa_respaldo": g["respaldo"].apply(lambda x: float(x.astype(bool).mean())),
        "versiones": g["version_modelo"].apply(lambda x: ",".join(sorted(x.dropna().astype(str).unique()))),
    }).reset_index()


def resumen_produccion(io=None) -> pd.DataFrame:
    """Solo lectura de lo que dejaron las ejecuciones de Kestra: enviadas (LOTES_ENVIOS),
    predicciones/latencia/respaldo/versiones (PREDICCIONES) y filas evaluadas (EVALUACION)."""
    io = io or IOSnowflake()
    out = io.leer_envios_conteos().merge(resumir_predicciones(io.leer_predicciones_resumen()),
                                         on=["lote_id", "h"], how="outer")
    out = out.merge(io.leer_evaluacion_conteos(), on=["lote_id", "h"], how="left")
    return out.sort_values(["h", "lote_id"]).reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("procesar")
    p.add_argument("lote_id")
    p.add_argument("--h", type=int, required=True, choices=[3, 7])
    p.add_argument("--url", default=os.getenv("URL_API", "http://localhost:8000"))
    p.add_argument("--bloque", type=int, default=1000)
    e = sub.add_parser("evaluar")
    e.add_argument("hasta_lote")
    e.add_argument("--h", type=int, required=True, choices=[3, 7])
    a = ap.parse_args(argv)
    if a.cmd == "procesar":
        r = procesar_lote(a.lote_id, a.h, a.url, a.bloque)
        print(json.dumps(r, ensure_ascii=False))
        return 1 if r["errores"] else 0
    out = evaluar_lotes_maduros(a.hasta_lote, a.h)
    print(json.dumps({"hasta_lote": a.hasta_lote, "h": a.h, "filas": len(out),
                      "lotes": sorted(out["lote_id"].unique().tolist())}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
