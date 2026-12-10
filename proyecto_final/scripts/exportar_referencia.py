"""Exporta la referencia de deriva: muestra fija del entrenamiento del champion (t < inicio del hold-out).

Por horizonte escribe `monitoreo/referencia_t{h}.parquet` con COLUMNAS_X + `probabilidad`
(la probabilidad del champion sobre esa misma muestra, tomada del fixture tests/fixtures/modelo_t{h}).
Es la distribución contra la que el PSI compara cada lote. Se commitea (< 2 MB por archivo) porque
el CI y el contenedor de Kestra no ven data/.

Uso: .venv/bin/python scripts/exportar_referencia.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import mlflow.sklearn

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from src.datos import COLUMNAS_X, cargar_obt, construir_tabla_modelado  # noqa: E402
from src.validacion import separar_holdout  # noqa: E402

N_MAX = 20_000
SEED = 42
DESTINO = RAIZ / "monitoreo"


def main() -> None:
    obt, _ = cargar_obt()
    for h in (3, 7):
        train, _ = separar_holdout(construir_tabla_modelado(obt, h), h)
        muestra = train.sample(min(N_MAX, len(train)), random_state=SEED).reset_index(drop=True)[COLUMNAS_X]
        modelo = mlflow.sklearn.load_model(str(RAIZ / "tests" / "fixtures" / f"modelo_t{h}"))
        muestra["probabilidad"] = modelo.predict_proba(muestra)[:, 1]
        ruta = DESTINO / f"referencia_t{h}.parquet"
        muestra.to_parquet(ruta, index=False, compression="zstd")
        print(f"t+{h}: {len(muestra)} filas, {ruta.stat().st_size / 1e6:.2f} MB, "
              f"fecha train < {train['fecha'].max().date()}")


if __name__ == "__main__":
    main()
