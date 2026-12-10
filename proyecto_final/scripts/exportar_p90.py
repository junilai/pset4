"""Exporta el P90 del período de entrenamiento (como en el PSet 3) a api/p90_entrenamiento.csv."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from src.datos import cargar_obt, construir_tabla_modelado  # noqa: E402
from src.validacion import separar_holdout, tabla_p90  # noqa: E402

SALIDA = RAIZ / "api" / "p90_entrenamiento.csv"
SALIDA_CATEGORIAS = RAIZ / "api" / "categorias.json"


def main() -> None:
    obt, _ = cargar_obt()
    partes = []
    categorias: dict[str, set] = {"cod_canton": set(), "region": set()}
    for h in (3, 7):
        train, _ = separar_holdout(construir_tabla_modelado(obt, h), h)
        p90 = tabla_p90(train).reset_index()
        p90.insert(0, "h", h)
        partes.append(p90)
        for col in categorias:
            categorias[col] |= set(train[col].astype(str))
    df = pd.concat(partes, ignore_index=True)[["h", "cod_canton", "dia_semana", "p90"]]
    SALIDA.parent.mkdir(exist_ok=True)
    df.to_csv(SALIDA, index=False)
    SALIDA_CATEGORIAS.write_text(
        json.dumps({k: sorted(v) for k, v in categorias.items()}, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8")
    print(f"{len(df)} filas -> {SALIDA}")


if __name__ == "__main__":
    main()
