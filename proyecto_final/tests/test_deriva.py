"""Métricas de deriva y de lote con datos sintéticos (sin Snowflake)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from monitoreo.deriva import (chi2, ks, metricas_desempeno, metricas_lote, metricas_sistema, pr_auc, psi,
                              psi_categorica)
from src.datos import COLUMNAS_X

RAIZ = Path(__file__).resolve().parents[1]


def test_psi_cero_en_misma_distribucion():
    x = np.random.default_rng(0).normal(size=5000)
    assert psi(x, x) == pytest.approx(0.0, abs=1e-9)
    y = np.random.default_rng(1).normal(size=5000)  # misma ley, otra muestra
    assert psi(x, y) < 0.05


def test_psi_alto_con_desplazamiento():
    x = np.random.default_rng(0).gamma(2.0, 10.0, size=5000)
    assert psi(x, x * 0.6) > 0.25  # la deriva inducida del proyecto (escala 0.6)


def test_psi_valores_fuera_de_rango_van_a_los_extremos_y_empates_no_rompen():
    ref = np.array([0.0] * 800 + list(range(200)), dtype=float)  # muchos empates -> aristas repetidas
    assert psi(ref, ref + 1000) > 0.25
    assert np.isfinite(psi(ref, np.full(50, -5.0)))


def test_psi_variable_binaria_y_constante():
    ref = np.array([0] * 900 + [1] * 100)
    assert psi(ref, ref) == pytest.approx(0.0, abs=1e-9)
    assert psi(ref, np.array([1] * 100)) > 0.25
    assert psi(np.zeros(100), np.zeros(10)) == pytest.approx(0.0, abs=1e-9)


def test_psi_categorica():
    ref = np.array(["Sierra"] * 60 + ["Costa"] * 40)
    assert psi_categorica(ref, ref) == pytest.approx(0.0, abs=1e-9)
    assert psi_categorica(ref, np.array(["Oriente"] * 30)) > 0.25  # categoría nueva y ausentes


def test_ks_y_chi2_de_respaldo():
    x = np.random.default_rng(0).normal(size=2000)
    estad, p = ks(x, x + 1.0)
    assert estad > 0.3 and p < 0.01
    estad, p = chi2(np.array(["a"] * 80 + ["b"] * 20), np.array(["a"] * 20 + ["b"] * 80))
    assert estad > 10 and p < 0.01


def test_pr_auc_coincide_con_sklearn():
    rng = np.random.default_rng(3)
    y = (rng.random(500) < 0.15).astype(int)
    p = np.round(np.clip(y * 0.2 + rng.random(500) * 0.8, 0, 1), 1)  # con empates
    assert pr_auc(y, p) == pytest.approx(average_precision_score(y, p))
    assert np.isnan(pr_auc(np.zeros(5), np.arange(5)))


def _ref(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.gamma(2.0, 10.0, n) for c in COLUMNAS_X})
    df["cod_canton"] = rng.choice(["0101", "0102", "0103"], n)
    df["region"] = rng.choice(["Sierra", "Costa"], n)
    df["probabilidad"] = rng.beta(2, 12, n)
    return df


def _lote(ref, escala=1.0, seed=1):
    lote = ref.sample(500, random_state=seed).reset_index(drop=True)
    num = [c for c in COLUMNAS_X if c not in ("cod_canton", "region")]
    lote[num] = lote[num] * escala
    lote["lote_id"], lote["h"] = "L05", 3
    lote["decision"] = np.where(lote["probabilidad"] >= 0.14, "alertar", "no_alertar")
    return lote


def test_metricas_lote_estructura_y_psi_sin_deriva():
    ref = _ref()
    m = metricas_lote(_lote(ref), ref)
    assert list(m.columns) == ["lote_id", "h", "tipo", "metrica", "feature", "valor"]
    psi_num = m[m["metrica"] == "psi"]
    assert set(psi_num["feature"]) >= set(COLUMNAS_X) and psi_num["valor"].max() < 0.1
    assert {"faltantes_pct", "fuera_rango_pct", "categorias_no_vistas", "ks_estadistico",
            "chi2_estadistico", "tasa_alertas", "prob_p50"} <= set(m["metrica"])
    assert m[m["metrica"] == "tasa_alertas"]["valor"].iloc[0] == pytest.approx(
        (_lote(ref)["decision"] == "alertar").mean())


def test_metricas_lote_detectan_deriva_faltantes_y_categoria_nueva():
    ref = _ref()
    lote = _lote(ref, escala=0.6)
    lote.loc[:49, "lag_7d"] = np.nan
    lote.loc[:9, "region"] = "Galapagos"
    m = metricas_lote(lote, ref).set_index(["metrica", "feature"])["valor"]
    assert m[("psi", "n_emergencias")] > 0.25
    assert m[("faltantes_pct", "lag_7d")] == pytest.approx(10.0)
    assert m[("categorias_no_vistas", "region")] == 1
    assert m[("fuera_rango_pct", "n_emergencias")] < 2.0  # 0.6x casi no sale del rango


def test_metricas_sistema():
    s = pd.DataFrame({"status": [200, 200, 200, 422, 500], "latencia_ms": [10, 20, 30, 5, 400], "n": [100] * 3 + [0, 0]})
    m = metricas_sistema(s, "L05", 3).set_index("metrica")["valor"]
    assert m["solicitudes"] == 5 and m["filas_enviadas"] == 300
    assert m["tasa_4xx"] == pytest.approx(0.2) and m["tasa_5xx"] == pytest.approx(0.2)
    assert m["latencia_p50_ms"] == pytest.approx(20) and m["latencia_p95_ms"] > 300
    assert metricas_sistema(pd.DataFrame(), "L05", 3).empty


def test_metricas_desempeno_fn_con_numero_de_alertas():
    ev = pd.DataFrame({
        "y":              [1, 1, 1, 0, 0, 0, 0, 0],
        "probabilidad":   [.9, .5, .1, .8, .2, .1, .1, .1],
        "decision":       ["alertar", "alertar", "no_alertar", "alertar"] + ["no_alertar"] * 4,
        "decision_regla": ["alertar", "no_alertar", "no_alertar", "no_alertar", "no_alertar", "alertar", "alertar", "alertar"]})
    m = metricas_desempeno(ev, "L03", 3).set_index("metrica")["valor"]
    assert set(metricas_desempeno(ev, "L03", 3)["tipo"]) == {"desempeno"}
    assert m["positivos"] == 3 and m["pr_auc"] == pytest.approx(average_precision_score(ev["y"], ev["probabilidad"]))
    assert (m["alertas_modelo"], m["fn_modelo"]) == (3, 1)
    assert (m["alertas_regla"], m["fn_regla"]) == (4, 2)
    assert (m["alertas_nada"], m["fn_nada"]) == (0, 3)
    assert m["tasa_alertas_modelo"] == pytest.approx(3 / 8)


def test_referencias_commiteadas_son_validas_y_livianas():
    for h in (3, 7):
        ruta = RAIZ / "monitoreo" / f"referencia_t{h}.parquet"
        df = pd.read_parquet(ruta)
        assert set(COLUMNAS_X) | {"probabilidad"} <= set(df.columns) and 1000 <= len(df) <= 20_000
        assert ruta.stat().st_size < 2_000_000
