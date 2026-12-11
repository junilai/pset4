"""Carga y preparación de datos del tablero (funciones puras; sin Streamlit ni mlflow/sklearn).

Lee ECU911.PRODUCCION (MONITOREO, ALERTAS, REENTRENAMIENTOS) y, si Snowflake no responde, los CSV de
docs/ con las mismas columnas en minúsculas (los genera scripts/exportar_evidencia.py).
"""
from __future__ import annotations

import os
from datetime import date
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
TABLAS = {"monitoreo": "MONITOREO", "alertas": "ALERTAS", "reentrenamientos": "REENTRENAMIENTOS"}
ESQUEMA = "ECU911.PRODUCCION"
CALENDARIO = ["mes_obj", "dia_semana", "dow_obj", "es_feriado", "es_feriado_obj"]
COLS = {
    "monitoreo": ["lote_id", "h", "tipo", "metrica", "feature", "valor", "ts"],
    "alertas": ["metrica", "umbral", "ventana", "severidad", "quien_recibe", "accion", "lote_id", "h",
                "feature", "valor", "disparada", "ts"],
    "reentrenamientos": ["lote_id", "h", "version_challenger", "version_champion_previa", "motivo_disparo",
                         "metricas", "decision", "decidido_por", "motivo_decision", "ts"],
}


def conexion_snowflake_desde_env():
    import snowflake.connector
    return snowflake.connector.connect(
        account=os.environ["SNOWFLAKE_ACCOUNT"], user=os.environ["SNOWFLAKE_USER"],
        password=os.environ["SNOWFLAKE_PASSWORD"], role=os.getenv("SNOWFLAKE_ROLE") or None,
        warehouse=os.getenv("SNOWFLAKE_WAREHOUSE") or None, database=os.getenv("SNOWFLAKE_DATABASE", "ECU911"))


def normalizar(df: pd.DataFrame, nombre: str) -> pd.DataFrame:
    """Columnas en minúsculas, todas las esperadas presentes, tipos básicos."""
    df = df.copy()
    df.columns = [str(c).lower() for c in df.columns]
    for c in COLS[nombre]:
        if c not in df:
            df[c] = pd.NA
    df = df[COLS[nombre]]
    if "lote_id" in df:
        df["lote_id"] = df["lote_id"].astype("string")
    if "h" in df:
        df["h"] = pd.to_numeric(df["h"], errors="coerce").astype("Int64")
    if "valor" in df:
        df["valor"] = pd.to_numeric(df["valor"], errors="coerce")
    if "feature" in df:
        df["feature"] = df["feature"].fillna("").astype(str)
    if "disparada" in df:
        df["disparada"] = df["disparada"].map(lambda v: str(v).strip().lower() in ("true", "1", "1.0")
                                              if not pd.isna(v) else False).astype(bool)
    if "ts" in df:
        df["ts"] = pd.to_datetime(df["ts"], errors="coerce")
    return df


def leer_snowflake(conexion=conexion_snowflake_desde_env) -> dict[str, pd.DataFrame]:
    con = conexion()
    try:
        out = {}
        for nombre, tabla in TABLAS.items():
            cur = con.cursor()
            cur.execute(f"SELECT * FROM {ESQUEMA}.{tabla}")
            out[nombre] = normalizar(cur.fetch_pandas_all(), nombre)
    finally:
        con.close()
    return out


def fechas_predichas(horizonte: int, conexion=conexion_snowflake_desde_env) -> list[date]:
    """Fechas objetivo con al menos una predicción guardada para el horizonte."""
    with conexion() as con, con.cursor() as cur:
        cur.execute(
            f"""SELECT DISTINCT l.FECHA_OBJ
                FROM {ESQUEMA}.LOTES_ENVIOS l
                JOIN {ESQUEMA}.PREDICCIONES p ON p.ID_PREDICCION = l.ID_PREDICCION
                WHERE l.H = %s AND l.FECHA_OBJ IS NOT NULL
                ORDER BY l.FECHA_OBJ DESC""",
            (horizonte,),
        )
        return [fecha for (fecha,) in cur.fetchall()]


def predicciones_por_dia(fecha: date, horizonte: int, conexion=conexion_snowflake_desde_env) -> pd.DataFrame:
    """Última predicción registrada por cantón para la fecha objetivo y el horizonte."""
    with conexion() as con, con.cursor() as cur:
        cur.execute(
            f"""SELECT l.COD_CANTON, COALESCE(d.CANTON, l.COD_CANTON) AS CANTON,
                       100 * p.PROBABILIDAD AS PROBABILIDAD_PCT, p.DECISION
                FROM {ESQUEMA}.LOTES_ENVIOS l
                JOIN {ESQUEMA}.PREDICCIONES p ON p.ID_PREDICCION = l.ID_PREDICCION
                LEFT JOIN ECU911.GOLD.DIM_CANTON d ON d.COD_CANTON = l.COD_CANTON
                WHERE l.FECHA_OBJ = %s AND l.H = %s
                QUALIFY ROW_NUMBER() OVER (
                    PARTITION BY l.COD_CANTON ORDER BY p.TS DESC, p.ID_PREDICCION
                ) = 1
                ORDER BY p.PROBABILIDAD DESC, l.COD_CANTON""",
            (fecha, horizonte),
        )
        df = cur.fetch_pandas_all()
    return df.rename(columns=str.lower)


def leer_csv(directorio: Path | str) -> dict[str, pd.DataFrame]:
    d = Path(directorio)
    archivos = {n: f"{n}.csv" for n in TABLAS}
    decisiones = d / "decisiones_reentrenamiento.csv"
    if decisiones.exists():
        archivos["reentrenamientos"] = decisiones.name
    return {nombre: normalizar(pd.read_csv(d / archivo), nombre) for nombre, archivo in archivos.items()}


def cargar(directorio_csv: Path | str, conexion=conexion_snowflake_desde_env) -> tuple[dict, str]:
    """(datos, fuente): Snowflake si responde; si no, CSV (fuente incluye el motivo del respaldo)."""
    try:
        return leer_snowflake(conexion), "Snowflake"
    except Exception as e:  # sin credenciales, red o tablas ausentes
        try:
            return leer_csv(directorio_csv), f"CSV ({directorio_csv}); Snowflake no disponible: {type(e).__name__}"
        except Exception as e2:
            raise RuntimeError(f"Sin Snowflake ({type(e).__name__}) ni CSV en {directorio_csv} ({e2})") from e2


def orden_lotes(df: pd.DataFrame) -> list[str]:
    return sorted(df["lote_id"].dropna().astype(str).unique())


def serie(monitoreo: pd.DataFrame, h: int, tipo: str, metricas: list[str], feature: str = "") -> pd.DataFrame:
    """Largo (lote_id, metrica, valor) de un tipo/horizonte; sin feature (feature == '')."""
    m = monitoreo[(monitoreo["h"] == h) & (monitoreo["tipo"] == tipo) & monitoreo["metrica"].isin(metricas)
                  & (monitoreo["feature"] == feature)]
    return m[["lote_id", "metrica", "valor"]].astype({"lote_id": str}).reset_index(drop=True)


def ancho(monitoreo: pd.DataFrame, h: int, tipo: str, metricas: list[str]) -> pd.DataFrame:
    """Pivot lote_id x metrica (índice ordenado; la última fila repetida de un lote gana)."""
    s = serie(monitoreo, h, tipo, metricas)
    if s.empty:
        return pd.DataFrame(columns=metricas)
    p = s.drop_duplicates(["lote_id", "metrica"], keep="last").pivot(index="lote_id", columns="metrica",
                                                                    values="valor").sort_index()
    return p.reindex(columns=[m for m in metricas if m in p.columns])


def psi_matriz(monitoreo: pd.DataFrame, h: int) -> pd.DataFrame:
    """Pivot lote_id x feature con el PSI por variable."""
    m = monitoreo[(monitoreo["h"] == h) & (monitoreo["tipo"] == "datos") & (monitoreo["metrica"] == "psi")
                  & (monitoreo["feature"] != "")]
    if m.empty:
        return pd.DataFrame()
    m = m.assign(lote_id=m["lote_id"].astype(str)).drop_duplicates(["lote_id", "feature"], keep="last")
    return m.pivot(index="lote_id", columns="feature", values="valor").sort_index()


def desempeno_largo(monitoreo: pd.DataFrame, h: int) -> pd.DataFrame:
    """FN y alertas de modelo/regla/nada por lote: columnas lote_id, estrategia, fn, alertas."""
    w = ancho(monitoreo, h, "desempeno", [f"{p}_{e}" for p in ("fn", "alertas") for e in ("modelo", "regla", "nada")])
    filas = []
    for lote, r in w.iterrows():
        for e in ("modelo", "regla", "nada"):
            filas.append({"lote_id": lote, "estrategia": {"modelo": "Modelo", "regla": "Regla", "nada": "No hacer nada"}[e],
                          "fn": r.get(f"fn_{e}"), "alertas": r.get(f"alertas_{e}")})
    return pd.DataFrame(filas, columns=["lote_id", "estrategia", "fn", "alertas"])


def marcas_alertas(alertas: pd.DataFrame, h: int) -> pd.DataFrame:
    """Lotes con alertas reales (disparada) del horizonte: lote_id, n_alertas, severidad_max, metricas."""
    a = alertas[(alertas["h"] == h) & alertas["disparada"]]
    if a.empty:
        return pd.DataFrame(columns=["lote_id", "n_alertas", "severidad_max", "metricas"])
    rango = {"alta": 3, "media": 2, "informativa": 1, "ninguna": 0}
    g = a.assign(lote_id=a["lote_id"].astype(str), _r=a["severidad"].map(rango).fillna(0))
    out = g.groupby("lote_id").agg(n_alertas=("metrica", "size"), _r=("_r", "max"),
                                   metricas=("metrica", lambda s: ", ".join(sorted(set(s))))).reset_index()
    inv = {v: k for k, v in rango.items()}
    out["severidad_max"] = out["_r"].map(inv)
    return out[["lote_id", "n_alertas", "severidad_max", "metricas"]]


def marcas_reentrenamientos(reent: pd.DataFrame, h: int) -> pd.DataFrame:
    """Un evento de reentrenamiento por lote del horizonte (lote_id, decision, version_challenger,
    motivo_disparo). El ciclo escribe varias filas por evento (disparado -> pendiente -> decisión): se
    toma la última por ts como decisión final y la última versión de challenger no vacía."""
    cols = ["lote_id", "decision", "version_challenger", "motivo_disparo"]
    r = reent[(reent["h"] == h) & reent["lote_id"].notna()]
    if r.empty:
        return pd.DataFrame(columns=cols)
    r = r.assign(lote_id=r["lote_id"].astype(str)).sort_values("ts", kind="stable")
    version = (r["version_challenger"].fillna("").astype(str).replace("", pd.NA)
               .groupby(r["lote_id"]).last().fillna(""))
    out = r.groupby("lote_id", sort=True).last()[["decision", "motivo_disparo"]]
    out["version_challenger"] = version
    return out.reset_index()[cols]


def banda_cv(config: dict, h: int) -> tuple[float, float, float]:
    """(media, piso, techo) = media ± k·desv de la CV del champion para el horizonte."""
    c = config["concepto"]
    cv = c["cv"].get(h) or c["cv"][str(h)]
    k = c["k_desviaciones"]
    return cv["media"], cv["media"] - k * cv["desv"], cv["media"] + k * cv["desv"]
