from datetime import date
from pathlib import Path

import mlflow.sklearn
import numpy as np
import pandas as pd
import pytest

from api.inferencia import puntuar
from monitoreo.alertas import evaluar
from monitoreo.deriva import psi
from src.datos import COLUMNAS_X
from src.reentrenar import gate
from src.simulacion import plan_replay

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def modelo_y_muestra():
    modelo = mlflow.sklearn.load_model(str(FIXTURES / "modelo"))
    filas = pd.read_csv(FIXTURES / "muestra.csv", dtype={"cod_canton": str})
    return modelo, filas


def test_modelo_prioriza_picos_en_el_decimo_superior(modelo_y_muestra):
    modelo, filas = modelo_y_muestra
    probabilidades = modelo.predict_proba(filas[COLUMNAS_X])[:, 1]
    prioridad = np.argsort(-probabilidades, kind="stable")[:len(filas) // 10]
    assert filas.target.iloc[prioridad].mean() >= 2 * filas.target.mean()


def test_consulta_individual_coincide_con_el_mismo_canton_en_lote(modelo_y_muestra):
    modelo, filas = modelo_y_muestra
    # La consulta del cantón no cambia por incluir otros cantones o reordenarlos.
    lote = filas.iloc[:31][COLUMNAS_X]
    primera = modelo.predict_proba(lote.iloc[[0]])[0, 1]
    invertido = modelo.predict_proba(lote.iloc[::-1])[-1, 1]
    assert primera == pytest.approx(invertido, abs=1e-12)


def test_regla_operativa_respeta_p90_del_canton_y_empate():
    entradas = [{"cod_canton": "1701", "dow_obj": 1, "prom_4_mismo_dia": p} for p in [10., 11.]]
    resultados = puntuar(entradas, [date(2026, 4, 3)]*2, None, {"p90": {"1701:1": 10}})
    assert [r["decision"] for r in resultados] == ["mantener_planificacion", "revisar_refuerzo_preventivo"]


def test_sin_p90_no_tranquiliza_al_operador():
    out = puntuar([{"cod_canton": "9999", "dow_obj": 1, "prom_4_mismo_dia": 0}], [date(2026, 4, 3)], None, {})[0]
    assert out["decision"] == "revision_manual_sin_datos" and out["respaldo"]


def test_drift_sin_caida_no_reentrena():
    d = [{"feature": "lag_7d", "psi": .33, "faltantes_pct": 0., "nuevas_pct": 0.}]
    diagnostico, _, re, alertas = evaluar("L09", d, {"pr_auc": .3, "positivos": 100, "reduccion_fn": .1}, {}, [])
    assert diagnostico == "deriva_sin_impacto" and not re and alertas[0]["tipo"] == "deriva"
    assert psi([20, 20], [20, 20]) == 0


def test_dos_caidas_y_proteccion_de_promocion():
    desempeno = {"pr_auc": .1, "positivos": 80, "reduccion_fn": -.1}
    assert not evaluar("L01", [], desempeno, {}, [])[2]
    assert evaluar("L02", [], desempeno, {}, [{"caida": True}])[2]
    champion = {"fn": 60, "precision": .3, "pr_auc": .25}
    candidato = {"fn": 42, "precision": .32, "pr_auc": .26}
    assert gate(champion, candidato, 65, [.2, .28, .31])["apto"]
    assert not gate(champion, {**candidato, "fn": 64}, 65, [.2, .28, .31])["apto"]
    assert not gate(champion, {**candidato, "precision": .1}, 65, [.2, .28, .31])["apto"]


def test_lotes_ordenados_y_separados():
    plan = list(plan_replay())
    assert len(plan) >= 8 and sum(x[3] for x in plan) == 1
    assert all(a[2] < b[1] for a, b in zip(plan, plan[1:]))
