"""Calcula media y desviación entre pliegues de la tasa de FN (umbral de producción) del champion y
las escribe en monitoreo/config_alertas.yml (reentrenamiento.negocio), conservando los comentarios.

    python scripts/calcular_desv_negocio.py            # escribe en config_alertas.yml
    python scripts/calcular_desv_negocio.py --dry-run  # solo imprime

Fuente: `oof.parquet` de la corrida de tuning del champion (tag `run_tuning` de su run final en MLflow;
columnas idx, fold, y, score). Necesita MLflow arriba (docker compose --profile ml up -d mlflow).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from src.experimento import configurar_mlflow  # noqa: E402
from src.reentrenar import actualizar_config_negocio, desv_cv_negocio  # noqa: E402

RUTA = RAIZ / "monitoreo" / "config_alertas.yml"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    configurar_mlflow()
    valores = {}
    for h in (3, 7):
        media, desv = desv_cv_negocio(h)
        valores[h] = (media, desv)
        print(f"t+{h}: tasa de FN en CV = {media:.5f} ± {desv:.5f}")
    if not a.dry_run:
        RUTA.write_text(actualizar_config_negocio(RUTA.read_text(encoding="utf-8"), valores), encoding="utf-8")
        print(f"escrito en {RUTA.relative_to(RAIZ)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
