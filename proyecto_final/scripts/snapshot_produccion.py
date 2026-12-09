"""Snapshot de produccion: OBT completa de Snowflake (sep-oct 2026 ya ingeridos) recortada
a fecha >= 2026-03-01 (fin del snapshot de entrenamiento del PSet 3 = 2026-02-28).

Salida (git-ignored): data/obt_produccion.parquet + data/obt_produccion.json
(sha256, filas, fecha min/max, fecha de corte, tabla origen, timestamp).
Tambien compara marzo-agosto contra data/obt_snapshot.parquet (PSet 3).

Uso:  python scripts/snapshot_produccion.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from src import datos  # noqa: E402

FECHA_CORTE = "2026-03-01"
SALIDA = RAIZ / "data" / "obt_produccion.parquet"
META = RAIZ / "data" / "obt_produccion.json"
TOL = 1e-9


def comparar(prod: pd.DataFrame, ref_path: Path) -> dict:
    """Compara marzo-agosto 2026 contra el snapshot del PSet 3 en las columnas comunes."""
    ref = datos.cargar_snapshot(ref_path)
    ref = ref[ref["fecha"] >= FECHA_CORTE]
    tope = ref["fecha"].max()
    p = prod[prod["fecha"] <= tope].reset_index(drop=True)
    r = ref.reset_index(drop=True)
    out = {"ref_filas": len(r), "prod_filas_mismo_rango": len(p), "ref_max_fecha": str(tope.date()),
           "mismas_llaves": bool((p[["cod_canton", "fecha"]].values == r[["cod_canton", "fecha"]].values).all())
           if len(p) == len(r) else False, "columnas_distintas": []}
    if not out["mismas_llaves"]:
        return out
    for c in [c for c in r.columns if c in p.columns]:
        a, b = p[c], r[c]
        if pd.api.types.is_float_dtype(a) or pd.api.types.is_float_dtype(b):
            ok = np.isclose(a.astype(float), b.astype(float), rtol=0, atol=TOL, equal_nan=True)
            if not ok.all():
                out["columnas_distintas"].append({"columna": c, "filas": int((~ok).sum()),
                                                  "max_abs": float(np.nanmax(np.abs(a.astype(float) - b.astype(float))))})
        else:
            ok = (a == b) | (a.isna() & b.isna())
            if not ok.fillna(False).all():
                out["columnas_distintas"].append({"columna": c, "filas": int((~ok.fillna(False)).sum())})
    return out


def main() -> None:
    tmp = SALIDA.with_name("obt_completa_tmp.parquet")
    datos.descargar_snapshot(tmp)  # OBT completa, tipada y ordenada
    try:
        df = pd.read_parquet(tmp)
    finally:
        tmp.unlink(missing_ok=True)
    df = datos._tipar(df)
    df = df[df["fecha"] >= FECHA_CORTE].reset_index(drop=True)
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(SALIDA, index=False)
    dup = int(df.duplicated(["cod_canton", "fecha"]).sum())
    meta = {
        "tabla_origen": datos.TABLA_ORIGEN,
        "fecha_corte": FECHA_CORTE,
        "filas": int(len(df)),
        "cantones": int(df["cod_canton"].nunique()),
        "fecha_min": str(df["fecha"].min().date()),
        "fecha_max": str(df["fecha"].max().date()),
        "duplicados_canton_fecha": dup,
        "sha256": hashlib.sha256(SALIDA.read_bytes()).hexdigest(),
        "generado_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    ref = datos.RUTA_SNAPSHOT
    if ref.exists():
        meta["comparacion_pset3_mar_ago"] = comparar(df, ref)
    META.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
