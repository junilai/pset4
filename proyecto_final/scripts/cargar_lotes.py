"""Construye los lotes semanales de producción y los sube a Snowflake.

    python scripts/cargar_lotes.py --dry-run            # solo imprime conteos (hold-out del PSet 3)
    python scripts/cargar_lotes.py --origen data/obt_produccion.parquet

Tablas: ECU911.PRODUCCION.LOTES (features + lote_id + h + alterado) y
ECU911.PRODUCCION.LOTES_TARGET (lote_id, h, cod_canton, fecha, fecha_obj, n_obj).
Idempotente: reemplaza (CREATE OR REPLACE) las tablas que carga. Credenciales desde .env.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from src.datos import COLUMNAS_X, HORIZONTES, cargar_snapshot, construir_tabla_modelado  # noqa: E402
from src.lotes import DESDE_LOTE_DERIVA, FACTOR_DERIVA, asignar_lotes, inducir_deriva  # noqa: E402

INICIO_PRODUCCION = pd.Timestamp("2026-03-01")
RUTA_HISTORIA = RAIZ / "data" / "obt_snapshot.parquet"
ESQUEMA = "ECU911.PRODUCCION"
COLS_LOTES = ["lote_id", "h", "alterado", "cod_canton", "fecha", "fecha_obj"] + [
    c for c in COLUMNAS_X if c != "cod_canton"]
COLS_TARGET = ["lote_id", "h", "cod_canton", "fecha", "fecha_obj", "n_obj"]


def construir(origen: Path) -> tuple[pd.DataFrame, dict]:
    """Tabla de producción de todos los horizontes con lotes y deriva aplicada."""
    obt = cargar_snapshot(origen)
    historia = cargar_snapshot(RUTA_HISTORIA)  # pre-marzo: `prom_4_mismo_dia` necesita 28 días previos
    obt = pd.concat([historia[historia["fecha"] < INICIO_PRODUCCION], obt], ignore_index=True)
    partes = []
    for h in HORIZONTES:
        # Se conservan las filas sin target (t+h > último día publicado): reciben predicción pero
        # no entran a LOTES_TARGET (spec 5.2).
        t = construir_tabla_modelado(obt, h, exigir_target=False)
        partes.append(t[t["fecha"] >= INICIO_PRODUCCION].assign(h=h))
    tabla = asignar_lotes(pd.concat(partes, ignore_index=True))
    return inducir_deriva(tabla, DESDE_LOTE_DERIVA, FACTOR_DERIVA)


def resumen(tabla: pd.DataFrame, desc: dict) -> None:
    print(f"lotes: {tabla['lote_id'].nunique()}  filas: {len(tabla)}")
    print("filas por horizonte:", tabla.groupby("h").size().to_dict())
    por_lote = tabla.groupby(["lote_id", "h"]).size().unstack()
    print("filas por lote y horizonte (min/max):", por_lote.min().to_dict(), por_lote.max().to_dict())
    print("primer lote:", por_lote.iloc[0].to_dict(), "| ultimo lote:", por_lote.iloc[-1].to_dict())
    print(f"deriva: desde {desc['desde_lote']} factor {desc['factor']} "
          f"cantones {len(desc['cantones_alterados'])} filas alteradas {desc['filas_alteradas']}")
    print("lotes alterados:", ", ".join(desc["lotes_alterados"]))


def _conectar():
    import snowflake.connector
    from dotenv import load_dotenv
    load_dotenv(RAIZ / ".env")
    faltan = [v for v in ("SNOWFLAKE_ACCOUNT", "SNOWFLAKE_USER", "SNOWFLAKE_PASSWORD") if not os.getenv(v)]
    if faltan:
        raise RuntimeError(f"Faltan variables en .env: {', '.join(faltan)}")
    return snowflake.connector.connect(
        account=os.environ["SNOWFLAKE_ACCOUNT"], user=os.environ["SNOWFLAKE_USER"],
        password=os.environ["SNOWFLAKE_PASSWORD"], role=os.getenv("SNOWFLAKE_ROLE"),
        warehouse=os.getenv("SNOWFLAKE_WAREHOUSE"), database=os.getenv("SNOWFLAKE_DATABASE", "ECU911"))


def _asegurar_esquema(con) -> None:
    """CREATE SCHEMA con el rol del pipeline; si no tiene permiso, usa el usuario admin del .env
    solo para ese paso y concede uso/escritura al rol."""
    cur = con.cursor()
    try:
        cur.execute(f"CREATE SCHEMA IF NOT EXISTS {ESQUEMA}")
        return
    except Exception as e:  # noqa: BLE001 - permiso insuficiente
        print(f"CREATE SCHEMA con el rol del pipeline falló ({type(e).__name__}); usando admin.")
    import snowflake.connector
    admin_u, admin_p = os.getenv("SNOWFLAKE_ADMIN_USER"), os.getenv("SNOWFLAKE_ADMIN_PASSWORD")
    if not (admin_u and admin_p):
        raise RuntimeError("Sin permiso para crear el esquema y faltan SNOWFLAKE_ADMIN_USER/PASSWORD en .env")
    rol = os.environ["SNOWFLAKE_ROLE"]
    adm = snowflake.connector.connect(account=os.environ["SNOWFLAKE_ACCOUNT"], user=admin_u, password=admin_p)
    try:
        c = adm.cursor()
        c.execute(f"CREATE SCHEMA IF NOT EXISTS {ESQUEMA}")
        c.execute(f"GRANT ALL ON SCHEMA {ESQUEMA} TO ROLE {rol}")
        c.execute(f"GRANT ALL ON ALL TABLES IN SCHEMA {ESQUEMA} TO ROLE {rol}")
        c.execute(f"GRANT ALL ON FUTURE TABLES IN SCHEMA {ESQUEMA} TO ROLE {rol}")
    finally:
        adm.close()


def subir(tabla: pd.DataFrame) -> None:
    from snowflake.connector.pandas_tools import write_pandas
    con = _conectar()
    try:
        _asegurar_esquema(con)
        for nombre, cols in (("LOTES", COLS_LOTES), ("LOTES_TARGET", COLS_TARGET)):
            df = tabla[cols].copy()
            if nombre == "LOTES_TARGET":
                df = df.dropna(subset=["n_obj"])  # sin target publicado: sin fila
            df.columns = [c.upper() for c in df.columns]
            if nombre == "LOTES":
                df = df.drop(columns=["N_OBJ"], errors="ignore")  # el target va solo en LOTES_TARGET
            for c in ("FECHA", "FECHA_OBJ"):
                df[c] = df[c].dt.date
            write_pandas(con, df, nombre, database="ECU911", schema="PRODUCCION",
                         auto_create_table=True, overwrite=True, quote_identifiers=False)
            print(f"{ESQUEMA}.{nombre}: {len(df)} filas")
    finally:
        con.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--origen", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true",
                    help="solo imprime conteos, sin subir (sin --origen usa el hold-out de obt_snapshot.parquet)")
    a = ap.parse_args()
    a.origen_explicito = a.origen is not None
    a.origen = a.origen or RAIZ / "data" / "obt_produccion.parquet"
    origen = a.origen if a.origen_explicito else (RAIZ / "data" / "obt_snapshot.parquet" if a.dry_run else a.origen)
    tabla, desc = construir(origen)
    resumen(tabla, desc)
    if not a.dry_run:
        subir(tabla)


if __name__ == "__main__":
    main()
