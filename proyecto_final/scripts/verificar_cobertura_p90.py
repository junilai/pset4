"""Exporta cobertura cantonal y sensibilidad del P90 antes del hold-out."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from src.datos import cargar_snapshot
from src.validacion import tabla_p90


def main() -> None:
    obt = cargar_snapshot()
    train = obt[obt.fecha < "2026-03-01"].copy()
    destino = RAIZ / "docs" / "resultados"
    dias = obt.groupby("cod_canton").agg(
        desde=("fecha", "min"), hasta=("fecha", "max"), dias=("fecha", "nunique"),
        dias_cero=("n_emergencias", lambda s: (s == 0).sum()),
    )
    positivos = obt[obt.n_emergencias > 0].assign(mes=lambda df: df.fecha.dt.to_period("M"))
    dias["meses_con_incidentes"] = positivos.groupby("cod_canton")["mes"].nunique()
    dias["meses_con_incidentes"] = dias["meses_con_incidentes"].fillna(0).astype(int)
    assert not obt.duplicated(["cod_canton", "fecha"]).any()
    assert dias.dias.eq((obt.fecha.max() - obt.fecha.min()).days + 1).all()
    dias.to_csv(destino / "cobertura_cantonal.csv")

    media = train.groupby("cod_canton")["n_emergencias"].mean()
    estrato = pd.qcut(media.rank(method="first"), 4, labels=["Q1 bajo", "Q2", "Q3", "Q4 alto"])
    temprano = train[train.fecha.dt.year == 2023]
    reciente = train[train.fecha.dt.year == 2025].copy()
    cambios = pd.concat(
        [tabla_p90(temprano).rename("p90_2023"), tabla_p90(reciente).rename("p90_2025")], axis=1
    ).reset_index()
    assert cambios[["p90_2023", "p90_2025"]].notna().all().all()
    cambios["cuartil"] = cambios.cod_canton.map(estrato)
    cambios["delta_abs"] = (cambios.p90_2025 - cambios.p90_2023).abs()
    # El conteo es entero y el target usa > P90. Cambios dentro del mismo entero no alteran la etiqueta.
    cambios["cambia_corte_entero"] = np.floor(cambios.p90_2023) != np.floor(cambios.p90_2025)
    resumen = cambios.groupby("cuartil", observed=True).agg(
        pares_canton_dia=("p90_2023", "size"),
        delta_abs_mediana=("delta_abs", "median"),
        p90_cero_2023=("p90_2023", lambda s: (s == 0).mean()),
        p90_cero_2025=("p90_2025", lambda s: (s == 0).mean()),
        cambia_corte_entero=("cambia_corte_entero", "mean"),
    )
    reciente = reciente.merge(cambios, on=["cod_canton", "dia_semana"], validate="many_to_one")
    resumen["tasa_2025_con_p90_2023"] = (
        reciente.assign(excede=reciente.n_emergencias > reciente.p90_2023)
        .groupby("cuartil", observed=True)["excede"].mean()
    )
    resumen.round(5).to_csv(destino / "estabilidad_p90.csv")
    print(len(obt), "filas", len(dias), "unidades", dias.dias.min(), "días por unidad")
    print(dias[["dias_cero", "meses_con_incidentes"]].agg(["sum", "min", "max"]))
    print(resumen.round(5).to_string())


if __name__ == "__main__":
    main()
