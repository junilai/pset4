"""Evaluación de alertas con métricas sintéticas."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from monitoreo.alertas import COLUMNAS_ALERTAS, cargar_config, evaluar_alertas

RAIZ = Path(__file__).resolve().parents[1]
CONFIG = cargar_config()


def _m(metrica, valor, tipo="datos", feature="", lote="L05", h=3):
    return {"lote_id": lote, "h": h, "tipo": tipo, "metrica": metrica, "feature": feature, "valor": valor}


def _eval(filas, historial=None):
    return evaluar_alertas(pd.DataFrame(filas), historial if historial is not None
                           else pd.DataFrame(columns=["lote_id", "h", "tipo", "metrica", "feature", "valor"]), CONFIG)


def test_config_trae_umbrales_y_cv_del_pset3():
    assert (CONFIG["psi"]["media"], CONFIG["psi"]["alta"]) == (0.1, 0.25)
    assert {"mes_obj", "dia_semana", "dow_obj", "es_feriado", "es_feriado_obj"} == set(CONFIG["psi"]["excluir_alerta"])
    cv = pd.read_csv(RAIZ / "docs" / "resultados" / "tuning_resumen.csv")
    for h in (3, 7):
        f = cv[(cv["h"] == h) & (cv["modelo"] == "HistGradientBoosting")].iloc[0]
        assert CONFIG["concepto"]["cv"][h]["media"] == pytest.approx(f["pr_auc_tuned"])
        assert CONFIG["concepto"]["cv"][h]["desv"] == pytest.approx(f["std_tuned"])
    assert yaml.safe_load((RAIZ / "monitoreo" / "config_alertas.yml").read_text(encoding="utf-8"))["sistema"]["tasa_5xx_max"] == 0.01


def test_alerta_dispara_solo_sobre_umbral():
    a = _eval([_m("psi", 0.05, feature="lag_7d"), _m("psi", 0.10, feature="lag_14d"),
               _m("psi", 0.12, feature="lag_1d"), _m("psi", 0.30, feature="n_emergencias")]).set_index("feature")
    assert list(a.columns[:6]) == COLUMNAS_ALERTAS[:6]
    assert set(COLUMNAS_ALERTAS) <= set(a.reset_index().columns)
    assert not a.loc["lag_7d", "disparada"] and not a.loc["lag_14d", "disparada"]  # 0.10 no supera 0.1
    assert a.loc["lag_1d", "disparada"] and a.loc["lag_1d", "severidad"] == "media"
    assert a.loc["n_emergencias", "disparada"] and a.loc["n_emergencias", "severidad"] == "alta"
    assert a.loc["n_emergencias", "umbral"] == 0.25 and a.loc["n_emergencias", "valor"] == 0.30


def test_deriva_datos_sola_no_pide_reentrenar():
    # Deriva fuerte de datos (PSI alta) sin alerta de desempeño: ninguna acción pide reentrenar.
    a = _eval([_m("psi", 0.9, feature="n_emergencias"), _m("psi", 0.4, feature="lag_7d"),
               _m("psi_probabilidad", 0.5, tipo="modelo"),
               _m("pr_auc", 0.19, tipo="desempeno", lote="L02")])
    disparadas = a[a["disparada"]]
    assert len(disparadas) == 3 and (disparadas["severidad"] == "alta").all()
    assert not disparadas["accion"].str.contains("reentren", case=False).any()
    assert disparadas["accion"].str.contains("investigar", case=False).all()
    assert not a[a["metrica"] == "pr_auc"]["disparada"].any()


def test_deriva_conceptual_bajo_media_menos_2_desv():
    piso = CONFIG["concepto"]["cv"][3]["media"] - 2 * CONFIG["concepto"]["cv"][3]["desv"]
    a = _eval([_m("pr_auc", piso + 0.01, tipo="desempeno", lote="L03"),
               _m("pr_auc", piso - 0.01, tipo="desempeno", lote="L04"),
               _m("pr_auc", 0.0, tipo="desempeno", lote="L04", h=7)]).set_index(["lote_id", "h"])
    assert not a.loc[("L03", 3), "disparada"]
    assert a.loc[("L04", 3), "disparada"] and a.loc[("L04", 3), "umbral"] == pytest.approx(piso)
    assert a.loc[("L04", 7), "disparada"]
    assert a.loc[("L04", 3), "severidad"] == "media"


def test_concepto_consecutivo_sube_a_alta_usando_historial():
    hist = pd.DataFrame([_m("pr_auc", 0.01, tipo="desempeno", lote="L03")])
    a = _eval([_m("pr_auc", 0.02, tipo="desempeno", lote="L04")], hist)
    assert a["severidad"].iloc[0] == "alta" and "reentrenamiento" in a["accion"].iloc[0]


def test_alertas_de_sistema_y_calidad():
    a = _eval([_m("tasa_5xx", 0.02, tipo="sistema"), _m("latencia_p95_ms", 12000, tipo="sistema"),
               _m("tasa_5xx", 0.0, tipo="sistema", h=7),
               _m("latencia_p95_ms", 6090, tipo="sistema", h=7),   # lote normal (incluye el INSERT en Snowflake)
               _m("faltantes_pct", 7.5, feature="lag_7d"), _m("fuera_rango_pct", 1.0, feature="lag_7d"),
               _m("categorias_no_vistas", 1, feature="region")])
    disp = a[a["disparada"]].set_index("metrica")
    assert set(disp.index) == {"tasa_5xx", "latencia_p95_ms", "faltantes_pct", "categorias_no_vistas"}
    assert disp.loc["tasa_5xx", "severidad"] == "alta" and "plataforma" in disp.loc["tasa_5xx", "quien_recibe"].lower()
    assert not a[(a["metrica"] == "tasa_5xx") & (a["h"] == 7)]["disparada"].any()
    assert not a[(a["metrica"] == "latencia_p95_ms") & (a["h"] == 7)]["disparada"].any()
    assert not a[a["metrica"] == "fuera_rango_pct"]["disparada"].any()


def test_metricas_sin_regla_no_generan_filas():
    assert _eval([_m("prob_media", 0.1, tipo="modelo"), _m("filas", 10)]).empty


def test_psi_de_calendario_es_informativo_no_dispara():
    a = _eval([_m("psi", 8.9, feature="mes_obj"), _m("psi", 0.24, feature="es_feriado"),
               _m("psi", 0.9, feature="n_emergencias")]).set_index("feature")
    assert not a.loc["mes_obj", "disparada"] and not a.loc["es_feriado", "disparada"]
    assert a.loc["n_emergencias", "disparada"]


def test_lote_semanal_realista_no_dispara_alertas_de_datos():
    from monitoreo.deriva import metricas_lote
    from src.datos import COLUMNAS_X
    rng = np.random.default_rng(0)
    n = 6000
    ref = pd.DataFrame({c: rng.gamma(2.0, 10.0, n) for c in COLUMNAS_X})
    ref["cod_canton"] = rng.choice([f"{i:04d}" for i in range(200)], n)
    ref["region"] = rng.choice(["Sierra", "Costa"], n)
    ref["dia_semana"] = rng.integers(1, 8, n); ref["dow_obj"] = rng.integers(1, 8, n)
    ref["mes_obj"] = rng.integers(1, 13, n)
    ref["es_feriado"] = (rng.random(n) < 0.03).astype(float); ref["es_feriado_obj"] = (rng.random(n) < 0.03).astype(float)
    # una semana ISO: 200 cantones x 7 días, un solo mes, dow 1..7 parejos, sin feriados
    lote = ref.sample(1400, random_state=2).reset_index(drop=True)
    lote["cod_canton"] = np.repeat([f"{i:04d}" for i in range(200)], 7)
    lote["dia_semana"] = lote["dow_obj"] = np.tile(np.arange(1, 8), 200).astype(float)
    lote["mes_obj"] = 6.0
    lote["es_feriado"] = lote["es_feriado_obj"] = 0.0
    lote["lote_id"], lote["h"] = "L05", 3
    m = metricas_lote(lote, ref)
    assert m[(m["metrica"] == "psi") & (m["feature"] == "mes_obj")]["valor"].iloc[0] > 0.25  # se guarda
    a = evaluar_alertas(m, pd.DataFrame(columns=m.columns), CONFIG)
    datos = a[a["metrica"].isin(["psi", "psi_probabilidad"]) & a["disparada"]]
    assert datos.empty, datos[["feature", "valor"]]
