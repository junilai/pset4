"""Pruebas de la simulación de producción con API y Snowflake simulados (fakes)."""
import numpy as np
import pandas as pd
import pytest

from src.datos import COLUMNAS_X
from src.simulacion import evaluar_lotes_maduros, procesar_lote, seleccionar_lotes_maduros


def _lote(n=7, lote="L05", h=3):
    fechas = pd.to_datetime("2026-06-01") + pd.to_timedelta(np.arange(n), unit="D")
    df = pd.DataFrame({c: [1.0] * n for c in COLUMNAS_X})
    df["cod_canton"] = [f"{101 + i:04d}" for i in range(n)]
    df["region"] = "Sierra"
    for c in ("dia_semana", "dow_obj", "mes_obj", "es_feriado_obj", "es_feriado"):
        df[c] = 1
    df["prom_4_mismo_dia"] = 10.0
    df["lote_id"], df["h"] = lote, h
    df["fecha"] = fechas
    df["fecha_obj"] = fechas + pd.Timedelta(days=h)
    df["alterado"] = False
    return df


class FakeIO:
    def __init__(self, lote=None, targets=None, envios_pred=None, features=None):
        self.lote, self.targets, self.envios_pred, self.features = lote, targets, envios_pred, features
        self.envios, self.borrados, self.evaluacion = [], [], None

    def leer_lote(self, lote_id, h):
        return self.lote
    def borrar_envios(self, lote_id, h):
        self.borrados.append((lote_id, h))
    def guardar_envios(self, df):
        self.envios.append(df)
    def leer_targets(self, h, hasta_lote):
        return self.targets
    def leer_fecha_obj_max(self, h, hasta_lote):
        return None          # sin dato de LOTES: la madurez se decide solo con LOTES_TARGET
    def leer_envios_predicciones(self, lotes, h):
        return self.envios_pred
    def leer_features(self, lotes, h):
        return self.features
    def reemplazar_evaluacion(self, df, lotes, h):
        self.evaluacion = (df, list(lotes), h)


def _api(fallar_en=()):
    llamadas = []

    def enviar(url, h, lote_id, observaciones):
        i = len(llamadas)
        llamadas.append({"url": url, "h": h, "lote_id": lote_id, "obs": observaciones})
        if i in fallar_en:
            return 503, {"detail": "caído"}
        preds = [{"id_prediccion": f"id-{i}-{k}", "probabilidad": 0.3, "decision": "alertar"}
                 for k in range(len(observaciones))]
        return 200, {"predicciones": preds}
    return enviar, llamadas


def test_procesar_lote_envia_en_bloques_y_registra_errores():
    io = FakeIO(lote=_lote(n=7))
    enviar, llamadas = _api(fallar_en={1})
    r = procesar_lote("L05", 3, "http://api:8000", bloque=3, io=io, enviar=enviar)
    assert [len(c["obs"]) for c in llamadas] == [3, 3, 1]          # 7 filas en bloques de 3
    assert all(c["lote_id"] == "L05" and c["h"] == 3 for c in llamadas)
    assert r["filas"] == 7 and r["bloques"] == 3 and r["enviadas"] == 4
    assert len(r["errores"]) == 1 and r["errores"][0]["status"] == 503 and r["errores"][0]["bloque"] == 1
    # el bloque 2 se procesó después del error
    envios = pd.concat(io.envios)
    assert len(envios) == 4 and set(envios.columns) >= {"lote_id", "h", "cod_canton", "fecha", "fecha_obj", "id_prediccion"}
    # emparejado por posición: la fila 0 del bloque 0 recibe id-0-0
    primera = envios.iloc[0]
    assert primera["id_prediccion"] == "id-0-0" and primera["cod_canton"] == "0101"
    assert io.borrados == [("L05", 3)]
    # tipos que valida la API: enteros como int, cantón como str
    obs = llamadas[0]["obs"][0]
    assert list(obs) == COLUMNAS_X
    assert type(obs["dia_semana"]) is int and type(obs["cod_canton"]) is str


def test_procesar_lote_excepcion_de_red_se_registra_y_continua():
    io = FakeIO(lote=_lote(n=4))
    n = {"i": 0}

    def enviar(url, h, lote_id, obs):
        n["i"] += 1
        if n["i"] == 1:
            raise ConnectionError("sin red")
        return 200, {"predicciones": [{"id_prediccion": "x"}] * len(obs)}
    r = procesar_lote("L05", 3, "http://api", bloque=2, io=io, enviar=enviar)
    assert r["enviadas"] == 2 and r["errores"][0]["status"] == 0


def _targets():
    """L01: 3 días, todo maduro para h=3; L02: parcial (un fecha_obj pasa de hoy); L03: sin target."""
    filas = []
    def add(lote, h, fecha, obj):
        filas.append({"lote_id": lote, "h": h, "cod_canton": "0101", "fecha": pd.Timestamp(fecha),
                      "fecha_obj": pd.Timestamp(obj), "n_obj": 5})
    J = lambda d: f"2026-06-{d:02d}"
    for d in range(3):  # L01: t = 1..3 jun
        add("L01", 3, J(1 + d), J(4 + d))
    add("L02", 3, "2026-06-08", "2026-06-11")
    add("L02", 3, "2026-06-09", "2026-06-12")   # <- 12 jun <= hoy (9 jun + ... ) depende de hasta_lote
    add("L02", 3, "2026-06-10", "2026-06-13")
    # h=7: L01 madura (fecha_obj <= 10 jun); L02 no
    for d in range(3):
        add("L01", 7, J(1 + d), J(8 + d))
    add("L02", 7, "2026-06-08", "2026-06-15")
    return pd.DataFrame(filas)


def test_seleccionar_lotes_maduros_todo_o_nada():
    t = _targets()
    # hasta_lote=L02 -> hoy = max fecha de L02 en h=3 = 10 jun; L02 tiene fecha_obj 13 jun > hoy
    assert seleccionar_lotes_maduros(t, "L02", 3) == ["L01"]
    # h=7: hoy = 8 jun (fecha de L02 h=7); L01 tiene fecha_obj 10 jun > hoy -> ninguno
    assert seleccionar_lotes_maduros(t, "L02", 7) == []
    # hasta_lote=L01: hoy=3 jun; L01 aún no madura
    assert seleccionar_lotes_maduros(t, "L01", 3) == []


def test_lote_con_target_parcial_no_madura_si_faltan_filas_sin_publicar():
    # Fin de la simulación: L02 (h=7) tiene filas cuyo target cae después del último dato publicado;
    # LOTES_TARGET solo trae las filas publicadas (todas <= hoy), pero el lote completo no ha madurado.
    t = pd.DataFrame([
        {"lote_id": "L01", "h": 7, "cod_canton": "0101", "fecha": pd.Timestamp("2026-10-20"),
         "fecha_obj": pd.Timestamp("2026-10-27"), "n_obj": 5},
        {"lote_id": "L02", "h": 7, "cod_canton": "0101", "fecha": pd.Timestamp("2026-10-24"),
         "fecha_obj": pd.Timestamp("2026-10-31"), "n_obj": 5},
    ])
    hoy = pd.Timestamp("2026-10-31")
    # fecha_obj máxima de TODAS las filas de cada lote (tabla LOTES): L02 llega al 1 nov
    esperado = pd.Series({"L01": pd.Timestamp("2026-10-27"), "L02": pd.Timestamp("2026-11-01")})
    assert seleccionar_lotes_maduros(t, "L02", 7, hoy=hoy) == ["L01", "L02"]        # sin LOTES: parcial entra
    assert seleccionar_lotes_maduros(t, "L02", 7, hoy=hoy, esperado=esperado) == ["L01"]

    io = FakeIO(targets=t)
    io.fecha_lote = lambda lote_id, h: hoy
    io.leer_fecha_obj_max = lambda h, hasta_lote: esperado
    io.leer_envios_predicciones = lambda lotes, h: pd.DataFrame()
    evaluar_lotes_maduros("L02", 7, io=io, df_p90=pd.DataFrame({"h": [7], "cod_canton": ["0101"],
                                                                  "dia_semana": [1], "p90": [3.0]}))
    assert io.evaluacion[1] == ["L01"]


def test_evaluar_solo_lotes_maduros():
    t = _targets()
    # h=3: se procesó L03 (hoy = 15 jun): L01 y L02 maduros (L02 fecha_obj max 13 jun)
    t3 = pd.concat([t, pd.DataFrame([{"lote_id": "L03", "h": 3, "cod_canton": "0101",
                                     "fecha": pd.Timestamp("2026-06-15"), "fecha_obj": pd.Timestamp("2026-06-18"),
                                     "n_obj": 1}])])
    # caso parcial: hasta L02 en h=3 -> L02 parcial excluido
    ids = {"id1", "id2", "id3", "id4", "id5", "id6"}
    def envios_pred(lotes, h):
        base = t[(t["h"] == h) & t["lote_id"].isin(lotes)].reset_index(drop=True)
        base = base.assign(id_prediccion=[f"id{i}" for i in range(len(base))], probabilidad=0.5,
                           decision="alertar", respaldo=False, version_modelo="3", run_id="r")
        return base.drop(columns="n_obj")
    def features(lotes, h):
        base = t[(t["h"] == h) & t["lote_id"].isin(lotes)][["lote_id", "h", "cod_canton", "fecha"]].copy()
        base["dow_obj"], base["prom_4_mismo_dia"] = 1, 100.0
        return base
    p90 = pd.DataFrame({"h": [3, 7], "cod_canton": ["0101", "0101"], "dia_semana": [1, 1], "p90": [3.0, 3.0]})

    io = FakeIO(targets=t3, envios_pred=None)
    io.leer_envios_predicciones = envios_pred
    io.leer_features = features
    out = evaluar_lotes_maduros("L02", 3, io=io, df_p90=p90)
    assert set(out["lote_id"]) == {"L01"}                      # L02 parcial excluido
    assert set(io.evaluacion[1]) == {"L01"} and io.evaluacion[2] == 3
    assert {"probabilidad", "decision", "respaldo", "version_modelo", "run_id", "n_obj", "y",
            "decision_regla"} <= set(out.columns)
    assert (out["y"] == 1).all()                               # n_obj=5 > P90=3
    assert (out["decision_regla"] == "alertar").all()          # 100 > 3

    # hasta L03: L01 y L02 maduros, L03 (sin días suficientes) no
    out = evaluar_lotes_maduros("L03", 3, io=io, df_p90=p90)
    assert set(out["lote_id"]) == {"L01", "L02"}

    # h=3 maduro y h=7 inmaduro para el mismo lote
    out7 = evaluar_lotes_maduros("L02", 7, io=io, df_p90=p90)
    assert out7.empty
    assert evaluar_lotes_maduros("L03", 3, io=io, df_p90=p90)["lote_id"].nunique() == 2


def test_evaluar_idempotente_reemplaza_por_lote_y_h():
    t = _targets()
    io = FakeIO(targets=t)
    io.leer_envios_predicciones = lambda lotes, h: pd.DataFrame()
    evaluar_lotes_maduros("L02", 3, io=io, df_p90=pd.DataFrame({"h": [3], "cod_canton": ["0101"],
                                                                  "dia_semana": [1], "p90": [3.0]}))
    assert io.evaluacion is not None and io.evaluacion[1] == ["L01"]


def test_resumen_produccion_solo_lee_y_resume():
    from src.simulacion import resumen_produccion

    class Lector:
        def leer_envios_conteos(self):
            return pd.DataFrame({"lote_id": ["L01", "L01"], "h": [3, 7], "enviadas": [4, 4]})
        def leer_predicciones_resumen(self):
            return pd.DataFrame({"lote_id": ["L01"] * 4, "h": [3] * 4, "latencia_ms": [10., 20., 30., 40.],
                                 "respaldo": [False, False, False, True], "version_modelo": ["3", "3", "3", None]})
        def leer_evaluacion_conteos(self):
            return pd.DataFrame({"lote_id": ["L01"], "h": [3], "filas_evaluadas": [4], "positivos": [1]})

    r = resumen_produccion(Lector()).set_index(["lote_id", "h"])
    assert r.loc[("L01", 3), "predicciones"] == 4 and r.loc[("L01", 3), "tasa_respaldo"] == 0.25
    assert r.loc[("L01", 3), "versiones"] == "3" and r.loc[("L01", 3), "filas_evaluadas"] == 4
    assert r.loc[("L01", 7), "enviadas"] == 4 and pd.isna(r.loc[("L01", 7), "predicciones"])
