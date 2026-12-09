"""Reentrenamiento: disparador, ventana, regla de promoción, aprobación humana (sin servidores)."""
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from src.datos import COLUMNAS_X, construir_tabla_modelado, obt_sintetica
from src.reentrenar import (
    actualizar_config_negocio,
    armar_ventana,
    debe_reentrenar,
    desv_negocio_desde_oof,
    hay_reentrenamiento_abierto,
    hiperparametros_desde_run,
    metricas_evaluacion,
    regla_promocion,
    separar_lote_evaluacion,
    tasa_fn,
    umbrales_disparo,
    verificar_no_visto,
)

RAIZ = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Datos sintéticos
# ---------------------------------------------------------------------------
def _lotes(ids, filas=4, n_obj=10.0, y=0):
    partes = []
    for i, lote in enumerate(ids):
        d = pd.DataFrame({c: np.ones(filas) for c in COLUMNAS_X})
        d["cod_canton"], d["region"] = "0101", "Sierra"
        d["lote_id"] = lote
        d["fecha"] = pd.Timestamp("2026-03-02") + pd.Timedelta(days=7 * i)
        d["fecha_obj"] = d["fecha"] + pd.Timedelta(days=3)
        d["n_obj"] = n_obj
        d["y"] = y
        partes.append(d)
    return pd.concat(partes, ignore_index=True)


def _base(n=10):
    d = _lotes(["X"], filas=n).drop(columns=["lote_id"])
    d["fecha"] = pd.Timestamp("2025-06-01")
    d["fecha_obj"] = d["fecha"] + pd.Timedelta(days=3)
    return d


def _historial(desempeno: dict[str, tuple[float, int, int]], procesados: list[str], h=3):
    """desempeno: lote -> (pr_auc, positivos, fn_modelo); procesados: lotes con métricas de datos."""
    filas = [{"lote_id": l, "h": h, "tipo": "datos", "metrica": "filas", "feature": "", "valor": 100.0}
             for l in procesados]
    for l, (pr, pos, fn) in desempeno.items():
        filas += [{"lote_id": l, "h": h, "tipo": "desempeno", "metrica": m, "feature": "", "valor": float(v)}
                  for m, v in (("pr_auc", pr), ("positivos", pos), ("fn_modelo", fn))]
    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------
# Ventana
# ---------------------------------------------------------------------------
def test_ventana_excluye_lotes_sin_target():
    lotes = _lotes(["L01", "L02", "L03"])
    lotes.loc[lotes.index[lotes["lote_id"] == "L03"][:2], "n_obj"] = np.nan   # target llegó a medias
    ventana, w = armar_ventana(_base(), lotes)
    assert "L03" not in set(ventana["lote_id"].dropna())
    assert set(ventana["lote_id"].dropna()) == {"L01", "L02"}
    assert len(ventana) == len(w) == 10 + 8
    # y además: con `hoy`, un lote cuyo horizonte no pasó tampoco entra aunque tenga n_obj
    ventana, _ = armar_ventana(_base(), lotes.assign(n_obj=10.0), hoy=pd.Timestamp("2026-03-11"))
    assert set(ventana["lote_id"].dropna()) == {"L01"}


def test_pesos_mayores_en_recientes():
    lotes = _lotes([f"L{i:02d}" for i in range(1, 6)])
    ventana, w = armar_ventana(_base(), lotes, peso_recientes=3.0, n_recientes=2)
    por_lote = pd.Series(w, index=ventana.index).groupby(ventana["lote_id"].fillna("base")).unique()
    assert list(por_lote["base"]) == [1.0]
    assert [list(por_lote[l]) for l in ("L01", "L02", "L03")] == [[1.0]] * 3
    assert [list(por_lote[l]) for l in ("L04", "L05")] == [[3.0]] * 2
    assert np.issubdtype(w.dtype, np.floating)


def test_separar_lote_evaluacion_retiene_el_mas_reciente():
    lotes = _lotes(["L01", "L02", "L03"])
    resto, ev, lote_id = separar_lote_evaluacion(lotes)
    assert lote_id == "L03" and set(ev["lote_id"]) == {"L03"} and "L03" not in set(resto["lote_id"])
    with pytest.raises(ValueError):
        separar_lote_evaluacion(lotes.iloc[:0])


# ---------------------------------------------------------------------------
# Métrica de negocio y regla de promoción
# ---------------------------------------------------------------------------
def test_tasa_fn_y_desv_negocio_desde_oof():
    assert tasa_fn(np.array([1, 1, 0, 1]), np.array([.9, .1, .9, .2]), 0.5) == pytest.approx(2 / 3)
    assert np.isnan(tasa_fn(np.array([0, 0]), np.array([.9, .1]), 0.5))
    oof = pd.DataFrame({"fold": [0] * 4 + [1] * 4, "y": [1, 1, 0, 0, 1, 1, 1, 1],
                        "score": [.9, .9, .1, .1, .1, .9, .9, .9], "idx": range(8)})
    # pliegue 0: tasa 0; pliegue 1: 1/4 -> desviación poblacional = 0.125
    assert desv_negocio_desde_oof(oof, 0.5) == pytest.approx(0.125)


def test_regla_promocion_exige_mas_de_una_desv():
    champ = {"tasa_fn": 0.50}
    ok, _ = regla_promocion(champ, {"tasa_fn": 0.40}, 0.05)
    assert ok
    igual, motivo = regla_promocion(champ, {"tasa_fn": 0.45}, 0.05)   # mejora == 1 desviación
    assert not igual and "no supera" in motivo
    peor, _ = regla_promocion(champ, {"tasa_fn": 0.60}, 0.05)
    assert not peor


def test_regla_promocion_falla_si_desv_no_calculada():
    with pytest.raises(ValueError, match="calcular_desv_negocio"):
        regla_promocion({"tasa_fn": .5}, {"tasa_fn": .1}, None)
    with pytest.raises(ValueError):
        regla_promocion({"tasa_fn": .5}, {"tasa_fn": .1}, float("nan"))


def test_metricas_evaluacion_incluye_igual_numero_de_alertas():
    y = np.array([1, 1, 1, 0, 0, 0])
    s = np.array([.9, .5, .05, .6, .01, .02])
    m = metricas_evaluacion(y, s, umbral=0.4, alertas_regla=1)
    assert m["positivos"] == 3 and m["alertas"] == 3 and m["fn"] == 1
    assert m["tasa_fn"] == pytest.approx(1 / 3)
    assert m["fn_igual_alertas_regla"] == 2          # solo la fila 0.9 se alerta
    assert 0 < m["pr_auc"] <= 1


# ---------------------------------------------------------------------------
# Disparador
# ---------------------------------------------------------------------------
UMB = dict(umbral=0.08, umbral_fn=0.8)


def test_disparo_por_desempeno_necesita_n_consecutivos():
    malo, bueno = (0.05, 10, 2), (0.20, 10, 2)
    procesados = [f"L{i:02d}" for i in range(1, 6)]
    h1 = _historial({"L01": bueno, "L02": bueno, "L03": malo}, procesados)
    assert debe_reentrenar(h1, 3, n=2, cada_k=99, **UMB)[0] is False
    h2 = _historial({"L01": bueno, "L02": malo, "L03": bueno, "L04": malo}, procesados)
    assert debe_reentrenar(h2, 3, n=2, cada_k=99, **UMB)[0] is False      # no consecutivos
    h3 = _historial({"L01": bueno, "L02": malo, "L03": malo}, procesados)
    ok, motivo = debe_reentrenar(h3, 3, n=2, cada_k=99, **UMB)
    assert ok and motivo.startswith("desempeno") and "L02" in motivo and "L03" in motivo
    # la tasa de FN sola también cuenta como mal desempeño
    fn_alto = (0.20, 10, 9)
    ok, motivo = debe_reentrenar(_historial({"L02": fn_alto, "L03": fn_alto}, procesados), 3, n=2,
                                 cada_k=99, **UMB)
    assert ok and "tasa_fn" in motivo
    # otro horizonte no cuenta
    assert debe_reentrenar(h3, 7, n=2, cada_k=99, **UMB)[0] is False


def test_disparo_por_calendario():
    procesados = [f"L{i:02d}" for i in range(1, 8)]
    assert debe_reentrenar(_historial({}, procesados), 3, n=2, cada_k=8, **UMB)[0] is False
    ok, motivo = debe_reentrenar(_historial({}, procesados + ["L08"]), 3, n=2, cada_k=8, **UMB)
    assert ok and motivo.startswith("calendario")
    # se cuenta desde el último reentrenamiento
    hist = _historial({}, [f"L{i:02d}" for i in range(1, 13)])
    assert debe_reentrenar(hist, 3, n=2, cada_k=8, desde_lote="L08", **UMB)[0] is False
    hist = _historial({}, [f"L{i:02d}" for i in range(1, 17)])
    assert debe_reentrenar(hist, 3, n=2, cada_k=8, desde_lote="L08", **UMB)[0] is True


def test_desempeno_anterior_al_ultimo_reentrenamiento_no_cuenta():
    malo = (0.05, 10, 2)
    hist = _historial({"L02": malo, "L03": malo}, [f"L{i:02d}" for i in range(1, 5)])
    assert debe_reentrenar(hist, 3, n=2, cada_k=99, desde_lote="L03", **UMB)[0] is False


def test_deriva_de_datos_sola_no_dispara():
    hist = _historial({}, ["L01", "L02"])
    psi = pd.DataFrame([{"lote_id": "L02", "h": 3, "tipo": "datos", "metrica": "psi",
                         "feature": "n_emergencias", "valor": 5.0}])
    assert debe_reentrenar(pd.concat([hist, psi]), 3, n=2, cada_k=8, **UMB)[0] is False


def test_umbrales_disparo_leen_config_y_fallan_si_falta_negocio():
    cfg = {"concepto": {"k_desviaciones": 2, "cv": {3: {"media": 0.2, "desv": 0.05}}},
           "reentrenamiento": {"k_desviaciones_fn": 2,
                               "negocio": {3: {"tasa_fn_media": 0.3, "tasa_fn_desv": 0.1}}}}
    assert umbrales_disparo(cfg, 3) == pytest.approx((0.1, 0.5))
    cfg["reentrenamiento"]["negocio"][3]["tasa_fn_desv"] = None
    with pytest.raises(ValueError, match="calcular_desv_negocio"):
        umbrales_disparo(cfg, 3)


def test_config_real_tiene_bloque_reentrenamiento():
    cfg = yaml.safe_load((RAIZ / "monitoreo" / "config_alertas.yml").read_text(encoding="utf-8"))
    r = cfg["reentrenamiento"]
    assert r["n_consecutivos"] == 2 and r["cada_k_lotes"] == 8
    assert set(r["negocio"]) == {3, 7}


def test_actualizar_config_negocio_conserva_comentarios():
    texto = (RAIZ / "monitoreo" / "config_alertas.yml").read_text(encoding="utf-8")
    nuevo = actualizar_config_negocio(texto, {3: (0.41, 0.07), 7: (0.39, 0.06)})
    cfg = yaml.safe_load(nuevo)
    assert cfg["reentrenamiento"]["negocio"][3] == {"tasa_fn_media": 0.41, "tasa_fn_desv": 0.07}
    assert cfg["reentrenamiento"]["negocio"][7]["tasa_fn_desv"] == 0.06
    assert nuevo.count("#") == texto.count("#") and cfg["psi"] == yaml.safe_load(texto)["psi"]


def test_hay_reentrenamiento_abierto():
    r = pd.DataFrame({"h": [3, 3, 7], "decision": ["pendiente", "rechazado", "disparado"],
                      "ts": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-01"])})
    assert hay_reentrenamiento_abierto(r, 3) is False
    assert hay_reentrenamiento_abierto(r, 7) is True
    assert hay_reentrenamiento_abierto(r.iloc[:0], 3) is False


# ---------------------------------------------------------------------------
# Hiperparámetros y "ninguno vio el lote"
# ---------------------------------------------------------------------------
def test_hiperparametros_desde_run():
    params = {"learning_rate": "0.05", "max_leaf_nodes": "15", "min_samples_leaf": "175",
              "l2_regularization": "0.07", "max_features": "0.4", "max_iter": "354", "seed": "42",
              "horizonte": "3", "tabla_origen": "x", "fecha_corte": "y", "dataset_sha256": "z",
              "dataset_filas": "1"}
    hp = hiperparametros_desde_run(params)
    assert hp == {"learning_rate": 0.05, "max_leaf_nodes": 15, "min_samples_leaf": 175,
                  "l2_regularization": 0.07, "max_features": 0.4, "max_iter": 354}
    with pytest.raises(KeyError):
        hiperparametros_desde_run({"learning_rate": "0.1"})


def test_verificar_no_visto():
    verificar_no_visto("L21", None)          # champion original: entrenado antes de producción
    verificar_no_visto("L21", "L19")
    with pytest.raises(ValueError):
        verificar_no_visto("L21", "L21")


def test_import_ligero_para_el_contenedor_de_monitoreo():
    codigo = ("import sys; import src.reentrenar; "
              "assert 'sklearn' not in sys.modules and 'mlflow' not in sys.modules, 'import pesado'")
    r = subprocess.run([sys.executable, "-c", codigo], cwd=RAIZ, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


# ---------------------------------------------------------------------------
# reentrenar / evaluar / promover / rechazar con fakes (sin MLflow ni Snowflake)
# ---------------------------------------------------------------------------
class FakeCliente:
    def __init__(self):
        self.alias = {("ecu911-t3-modelo", "champion"): "1"}
        self.versiones = {("ecu911-t3-modelo", "1"): SimpleNamespace(version="1", run_id="run-champ", tags={})}
        self.runs = {"run-champ": SimpleNamespace(data=SimpleNamespace(
            params={"learning_rate": "0.1", "max_leaf_nodes": "15", "min_samples_leaf": "20",
                    "l2_regularization": "0.1", "max_features": "1.0", "max_iter": "30", "seed": "42"},
            tags={"familia": "boosting", "run_tuning": "run-tuning"}))}

    def get_model_version_by_alias(self, nombre, alias):
        return self.versiones[(nombre, self.alias[(nombre, alias)])]

    def get_model_version(self, nombre, version):
        return self.versiones[(nombre, str(version))]

    def get_run(self, run_id):
        return self.runs[run_id]

    def set_registered_model_alias(self, nombre, alias, version):
        self.alias[(nombre, alias)] = str(version)

    def set_model_version_tag(self, nombre, version, clave, valor):
        self.versiones[(nombre, str(version))].tags[clave] = str(valor)


class FakeIO:
    def __init__(self, base, lotes):
        self.base, self.lotes, self.filas = base, lotes, []

    def leer_train_base(self, h):
        return self.base

    def leer_lotes_etiquetados(self, h):
        return self.lotes, self.lotes["fecha_obj"].max()

    def registrar_reentrenamiento(self, fila):
        self.filas.append(fila)

    def leer_reentrenamientos(self, h):
        return pd.DataFrame(self.filas)


@pytest.fixture(scope="module")
def datos_sinteticos():
    t = construir_tabla_modelado(obt_sintetica(n_cantones=4, n_dias=260, seed=3), 3)
    t["y"] = (t["n_obj"] > t.groupby("cod_canton")["n_obj"].transform(lambda s: s.quantile(0.8))).astype(int)
    corte = t["fecha"].max() - pd.Timedelta(days=27)
    base = t[t["fecha"] < corte - pd.Timedelta(days=3)].reset_index(drop=True)
    prod = t[t["fecha"] >= corte].copy()
    prod["lote_id"] = "L" + ((prod["fecha"] - corte).dt.days // 7 + 1).astype(str).str.zfill(2)
    return base, prod.reset_index(drop=True)


def test_reentrenar_registra_challenger_sin_ver_el_lote_de_evaluacion(datos_sinteticos):
    from src.reentrenar import reentrenar
    base, prod = datos_sinteticos
    cliente, io, llamadas = FakeCliente(), FakeIO(base, prod), {}

    def registrar(nombre, fase, familia, h, params, resultado, meta, **kw):
        llamadas.update(nombre=nombre, fase=fase, familia=familia, params=params, meta=meta, **kw)
        pipe = kw["pipeline"]
        assert pipe.named_steps["modelo"].n_iter_ > 0           # entrenado
        return "run-nuevo"

    def registrar_modelo(uri, nombre):
        assert uri == "runs:/run-nuevo/modelo"
        cliente.versiones[(nombre, "2")] = SimpleNamespace(version="2", run_id="run-nuevo", tags={})
        return "2"

    version = reentrenar(3, "desempeno: prueba", io=io, cliente=cliente, registrar=registrar,
                         registrar_modelo=registrar_modelo, configurar=lambda: None)
    assert version == "2"
    assert cliente.alias[("ecu911-t3-modelo", "challenger")] == "2"
    assert cliente.alias[("ecu911-t3-modelo", "champion")] == "1"               # nunca automático
    assert llamadas["fase"] == "reentrenamiento" and llamadas["familia"] == "boosting"
    assert llamadas["tags_extra"]["motivo"] == "desempeno: prueba"
    assert llamadas["tags_extra"]["lote_evaluacion"] == "L04"
    assert llamadas["tags_extra"]["lote_max_ventana"] == "L03"
    assert llamadas["tags_extra"]["run_tuning"] == "run-tuning"
    assert llamadas["params"]["max_iter"] == 30
    assert cliente.versiones[("ecu911-t3-modelo", "2")].tags["lote_evaluacion"] == "L04"
    assert llamadas["meta"]["filas"] == len(base) + (prod["lote_id"] < "L04").sum()


def test_promover_y_rechazar_registran_decision():
    from src.reentrenar import promover, rechazar
    cliente = FakeCliente()
    cliente.versiones[("ecu911-t3-modelo", "2")] = SimpleNamespace(version="2", run_id="r2", tags={})
    cliente.versiones[("ecu911-t3-modelo", "3")] = SimpleNamespace(version="3", run_id="r3", tags={})
    io = FakeIO(None, None)
    io.filas.append({"h": 3, "version_challenger": "2", "decision": "pendiente", "motivo_disparo": "calendario",
                     "version_champion_previa": "1", "metricas": json.dumps({"recomendacion": "promover"}), "lote_id": "L08", "ts": pd.Timestamp("2026-01-01")})
    promover(3, "2", decidido_por="ana", motivo="mejora clara", cliente=cliente, io=io)
    assert cliente.alias[("ecu911-t3-modelo", "champion")] == "2"
    assert cliente.versiones[("ecu911-t3-modelo", "2")].tags["champion_previo"] == "1"
    fila = io.filas[-1]
    assert (fila["decision"], fila["version_champion_previa"], fila["decidido_por"]) == ("promovido", "1", "ana")
    assert fila["motivo_disparo"] == "calendario" and json.loads(fila["metricas"]) == {"recomendacion": "promover"}

    with pytest.raises(ValueError, match="evaluación favorable"):
        promover(3, "3", decidido_por="ana", motivo="votación", cliente=cliente, io=io)
    rechazar(3, "3", "no mejora", decidido_por="ana", cliente=cliente, io=io)
    assert cliente.alias[("ecu911-t3-modelo", "champion")] == "2"
    assert cliente.versiones[("ecu911-t3-modelo", "3")].tags["decision"] == "rechazado"
    assert io.filas[-1]["decision"] == "rechazado" and io.filas[-1]["motivo_decision"] == "no mejora"


def test_evaluar_compara_en_el_lote_retenido_y_recomienda(datos_sinteticos, monkeypatch):
    from src import reentrenar as R
    base, prod = datos_sinteticos
    cliente = FakeCliente()
    cliente.versiones[("ecu911-t3-modelo", "2")] = SimpleNamespace(
        version="2", run_id="run-nuevo", tags={"lote_evaluacion": "L04", "motivo": "calendario"})
    cliente.runs["run-nuevo"] = SimpleNamespace(data=SimpleNamespace(params={}, tags={"lote_max_ventana": "L03"}))

    class Modelo:
        def __init__(self, s):
            self.s = s

        def predict_proba(self, X):
            return np.column_stack([1 - self.s(X), self.s(X)])

    ev = prod[prod["lote_id"] == "L04"].reset_index(drop=True)
    y = ev["y"].to_numpy()
    modelos = {"1": Modelo(lambda X: np.zeros(len(X))),                  # nunca alerta -> todo FN
               "2": Modelo(lambda X: y[: len(X)] * 0.9 + 0.01)}         # perfecto
    io = FakeIO(base, prod)
    io.leer_lote_evaluacion = lambda h, lote: ev.assign(decision_regla="no_alertar")
    r = R.evaluar(3, "2", io=io, cliente=cliente, cargar_modelo=lambda nombre, v: modelos[str(v)],
                  desv=0.05)
    assert r["lote_id"] == "L04" and r["recomendacion"] == "promover"
    assert r["champion"]["tasa_fn"] == 1.0 and r["challenger"]["tasa_fn"] == 0.0
    assert io.filas[-1]["decision"] == "pendiente" and io.filas[-1]["version_challenger"] == "2"
    assert cliente.alias[("ecu911-t3-modelo", "champion")] == "1"


# ---------------------------------------------------------------------------
# Flows de Kestra
# ---------------------------------------------------------------------------
def _tareas(tareas):
    for t in tareas:
        yield t
        for clave in ("then", "else", "tasks"):
            yield from _tareas(t.get(clave, []))


def test_flow_reentrenamiento_pausa_antes_de_promover():
    flow = yaml.safe_load((RAIZ / "kestra" / "reentrenamiento.yml").read_text(encoding="utf-8"))
    assert (flow["namespace"], flow["id"]) == ("ecu911", "reentrenamiento")
    assert {i["id"] for i in flow["inputs"]} >= {"h", "motivo"}
    ids = [t["id"] for t in flow["tasks"]]
    pausa = next(t for t in flow["tasks"] if t["type"] == "io.kestra.plugin.core.flow.Pause")
    assert {i["id"] for i in pausa["onResume"]} >= {"aprobar", "motivo"}
    assert "pauseDuration" not in pausa                       # sin decisión automática por tiempo
    decision = next(t for t in flow["tasks"] if t["type"] == "io.kestra.plugin.core.flow.If")
    assert ids.index(pausa["id"]) < ids.index(decision["id"])
    assert pausa["id"] in decision["condition"] and "aprobar" in decision["condition"]
    assert "promover" in " ".join(decision["then"][0]["commands"])
    assert "rechazar" in " ".join(decision["else"][0]["commands"])
    entrenar = flow["tasks"][0]
    assert entrenar["env"]["MLFLOW_TRACKING_URI"] == "http://mlflow:5000"
    assert entrenar["taskRunner"]["networkMode"] == "pset2" and "memory" in entrenar["taskRunner"]
    todas = " ".join(" ".join(t.get("commands", [])) for t in _tareas(flow["tasks"]))
    assert todas.count("promover") == 1                        # solo dentro de la rama aprobada
    assert flow.get("errors")


def test_monitoreo_lanza_reentrenamiento_sin_esperar():
    flow = yaml.safe_load((RAIZ / "kestra" / "monitoreo.yml").read_text(encoding="utf-8"))
    subs = [t for t in _tareas(flow["tasks"]) if t["type"].endswith("Subflow")]
    assert {s["inputs"]["h"] for s in subs} == {3, 7}
    for s in subs:
        assert (s["flowId"], s["namespace"], s["wait"]) == ("reentrenamiento", "ecu911", False)
        assert "motivo" in s["inputs"]
    assert "src/reentrenar.py" in flow["tasks"][0]["namespaceFiles"]["include"]


def test_monitoreo_decide_disparo_y_no_relanza_si_hay_uno_abierto():
    from monitoreo.ejecutar import evaluar_disparos
    cfg = {"concepto": {"k_desviaciones": 2, "cv": {3: {"media": 0.2, "desv": 0.05},
                                                     7: {"media": 0.2, "desv": 0.05}}},
           "reentrenamiento": {"n_consecutivos": 2, "cada_k_lotes": 8, "k_desviaciones_fn": 2,
                               "negocio": {3: {"tasa_fn_media": 0.3, "tasa_fn_desv": 0.1},
                                           7: {"tasa_fn_media": 0.3, "tasa_fn_desv": 0.1}}}}
    malo = (0.05, 10, 2)

    class IO:
        def __init__(self):
            self.filas = []

        def historial_disparo(self, h):
            return _historial({"L02": malo, "L03": malo} if h == 3 else {}, ["L01", "L02", "L03"], h=h)

        def leer_reentrenamientos(self, h):
            return pd.DataFrame(self.filas)

        def registrar_reentrenamiento(self, fila):
            self.filas.append(fila)

    io = IO()
    r = evaluar_disparos("L03", io=io, config=cfg)
    assert r[3][0] is True and r[7][0] is False
    assert io.filas[-1]["decision"] == "disparado" and io.filas[-1]["lote_id"] == "L03"
    r = evaluar_disparos("L04", io=io, config=cfg)                  # ya hay uno abierto para h=3
    assert r[3][0] is False and "abierto" in r[3][1] and len(io.filas) == 1


def test_git_commit_sin_git_no_rompe(monkeypatch):
    from src import experimento

    def falla(*a, **k):
        raise FileNotFoundError("git")
    monkeypatch.setattr(experimento.subprocess, "run", falla)
    monkeypatch.setenv("GIT_COMMIT", "abc123")
    assert experimento.git_commit() == "abc123" and experimento.git_dirty() == "desconocido"


def test_desv_cv_negocio_lee_oof_de_la_corrida_de_tuning_del_champion():
    from src.produccion import UMBRALES
    from src.reentrenar import desv_cv_negocio
    oof = pd.DataFrame({"fold": [0] * 4 + [1] * 4, "y": [1, 1, 0, 0, 1, 1, 1, 1],
                        "score": [.9, .9, .1, .1, .1, .9, .9, .9], "idx": range(8)})
    pedidos = []
    media, desv = desv_cv_negocio(3, cliente=FakeCliente(), descargar=lambda r: pedidos.append(r) or oof)
    assert pedidos == ["run-tuning"]
    assert (media, desv) == pytest.approx((0.125, desv_negocio_desde_oof(oof, UMBRALES[3])))
    nuevo = actualizar_config_negocio((RAIZ / "monitoreo" / "config_alertas.yml").read_text(encoding="utf-8"), {3: (1, 2), 7: (3, 4)})
    assert "PENDIENTE: scripts" not in nuevo.split("negocio:")[-1].split("\n# ---")[0]
