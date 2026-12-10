"""Pruebas de lotes semanales, revelado del target y deriva inducida (sin datos ni Snowflake)."""
import numpy as np
import pandas as pd
import pytest

from src.datos import COLUMNAS_X, construir_tabla_modelado, obt_sintetica
from src.lotes import (COLUMNAS_VOLUMEN, asignar_lotes, etiquetar_produccion, inducir_deriva,
                       revelar_targets)


@pytest.fixture(scope="module")
def tabla():
    obt = obt_sintetica(n_cantones=8, n_dias=400)
    t = construir_tabla_modelado(obt, 3)
    t = t[t["fecha"] >= "2022-03-01"].reset_index(drop=True)
    return asignar_lotes(t)


def test_lotes_son_semanas_consecutivas_y_al_menos_8(tabla):
    ids = sorted(tabla["lote_id"].unique())
    assert len(ids) >= 8
    assert ids[0] == "L01" and ids == [f"L{i:02d}" for i in range(1, len(ids) + 1)]
    semanas = tabla.groupby("lote_id")["fecha"].agg(lambda s: s.dt.isocalendar().week.nunique())
    assert (semanas == 1).all()
    # ordenados: la fecha mínima de cada lote crece con el id
    minimos = tabla.groupby("lote_id")["fecha"].min().to_numpy()
    assert (np.diff(minimos.astype("int64")) > 0).all()
    # semanas ISO consecutivas (7 días entre lunes)
    lunes = (tabla.groupby("lote_id")["fecha"].min() - pd.to_timedelta(
        tabla.groupby("lote_id")["fecha"].min().dt.dayofweek, unit="D")).to_numpy()
    assert (np.diff(lunes).astype("timedelta64[D]").astype(int) == 7).all()


def test_revelar_respeta_horizonte(tabla):
    hasta = tabla["fecha_obj"].min() + pd.Timedelta(days=20)
    rev = revelar_targets(tabla, hasta)
    assert len(rev) > 0
    assert (rev["fecha_obj"] <= hasta).all()
    assert len(rev) < len(tabla)
    # los lotes cuyo target aún no llegó no aparecen completos
    pendientes = set(tabla["lote_id"]) - set(rev["lote_id"])
    assert pendientes
    assert len(revelar_targets(tabla, tabla["fecha_obj"].min() - pd.Timedelta(days=1))) == 0


def test_deriva_no_toca_target_y_es_reproducible(tabla):
    a, desc_a = inducir_deriva(tabla, "L05", factor=0.6, seed=42)
    b, desc_b = inducir_deriva(tabla, "L05", factor=0.6, seed=42)
    pd.testing.assert_frame_equal(a, b)
    assert desc_a == desc_b
    for c in ["n_obj", "fecha", "fecha_obj", "cod_canton", "lote_id", "dia_semana", "dow_obj",
              "mes_obj", "es_feriado", "es_feriado_obj", "region"]:
        pd.testing.assert_series_equal(a[c], tabla[c], check_names=False)
    assert not tabla.equals(a)  # no muta la entrada
    assert len(desc_a["cantones_alterados"]) == 4  # mitad de 8
    assert "n_emergencias" in desc_a["columnas"] and "prom_4_mismo_dia" in desc_a["columnas"]
    assert set(desc_a["columnas"]) <= set(COLUMNAS_X)
    c2, desc_c = inducir_deriva(tabla, "L05", seed=7)
    assert desc_c["cantones_alterados"] != desc_a["cantones_alterados"]


def test_deriva_solo_desde_lote_indicado(tabla):
    d, desc = inducir_deriva(tabla, "L05", factor=0.6)
    alt = d["cod_canton"].isin(desc["cantones_alterados"]) & (d["lote_id"] >= "L05")
    assert (d["alterado"] == alt).all()
    assert alt.any()
    for c in desc["columnas"]:
        np.testing.assert_allclose(d.loc[alt, c], tabla.loc[alt, c] * 0.6)
        pd.testing.assert_series_equal(d.loc[~alt, c], tabla.loc[~alt, c], check_dtype=False)
    # permanente hasta el último lote
    ultimo = tabla["lote_id"].max()
    assert d.loc[(d["lote_id"] == ultimo) & d["cod_canton"].isin(desc["cantones_alterados"]), "alterado"].all()
    assert desc["desde_lote"] == "L05" and desc["lotes_alterados"][-1] == ultimo


def test_etiquetar_produccion_usa_p90_fijo(tabla):
    p90 = tabla[["cod_canton", "dow_obj"]].drop_duplicates().rename(columns={"dow_obj": "dia_semana"})
    p90["h"] = 3
    p90["p90"] = 5.0
    y = etiquetar_produccion(tabla, p90, 3)
    np.testing.assert_array_equal(y, (tabla["n_obj"].to_numpy() > 5.0).astype(int))
    # el P90 de otro horizonte no se usa
    p90_otro = p90.assign(h=7)
    assert etiquetar_produccion(tabla, p90_otro, 3).sum() == 0
