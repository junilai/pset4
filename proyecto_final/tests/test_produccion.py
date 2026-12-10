from pathlib import Path

import pandas as pd
import pytest

from src.produccion import cargar_p90, decidir, p90_para, regla_respaldo

RUTA_P90 = Path(__file__).resolve().parents[1] / "api" / "p90_entrenamiento.csv"


def test_decidir_en_el_umbral_alerta():
    assert decidir(0.14057, 3) == "alertar"
    assert decidir(0.14056, 3) == "no_alertar"
    assert decidir(0.15664, 7) == "alertar"


def test_p90_csv_cubre_224_cantones_y_7_dias():
    df = cargar_p90(RUTA_P90)
    assert list(df.columns) == ["h", "cod_canton", "dia_semana", "p90"]
    for h in (3, 7):
        sub = df[df["h"] == h]
        assert len(sub) == 224 * 7
        assert sub["cod_canton"].nunique() == 224
        assert sorted(sub["dia_semana"].unique()) == list(range(1, 8))
        assert not sub.isna().any().any()


def test_p90_para_devuelve_none_sin_fila():
    df = pd.DataFrame({"h": [3], "cod_canton": ["0101"], "dia_semana": [1], "p90": [5.0]})
    assert p90_para(df, 3, "0101", 1) == 5.0
    assert p90_para(df, 3, "0101", 2) is None
    assert p90_para(df, 7, "0101", 1) is None


def _p90_mini():
    return pd.DataFrame({"h": [3], "cod_canton": ["0101"], "dia_semana": [2], "p90": [10.0]})


def _filas(cantones, promedios, dow=2):
    return pd.DataFrame({"cod_canton": cantones, "dow_obj": dow, "prom_4_mismo_dia": promedios})


def test_regla_respaldo_alerta_si_supera_p90():
    out = regla_respaldo(_filas(["0101", "0101"], [20.0, 5.0]), _p90_mini(), 3)
    assert list(out["decision"]) == ["alertar", "no_alertar"]
    assert out["respaldo"].all()
    assert out["probabilidad"].iloc[0] == pytest.approx(10 / 11)
    assert out["probabilidad"].iloc[1] == 0.0


def test_regla_respaldo_sin_p90_no_alerta():
    out = regla_respaldo(_filas(["9999"], [500.0]), _p90_mini(), 3)
    assert out["decision"].iloc[0] == "no_alertar"
    assert bool(out["respaldo"].iloc[0]) is True
    assert out["probabilidad"].iloc[0] == 0.0
