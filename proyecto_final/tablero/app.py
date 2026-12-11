"""Tablero Streamlit del monitoreo en producción simulada (sistema, modelo, deriva).

Lee ECU911.PRODUCCION con caché (TTL 5 min); si Snowflake no responde usa los CSV de docs/
(o del directorio en TABLERO_CSV_DIR). Barras verticales: lotes con alertas disparadas (rojo) y
reentrenamientos (azul, con su decisión).
"""
from __future__ import annotations

import os
import sys
from datetime import date, timedelta
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
import yaml

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from tablero import datos  # noqa: E402

DIR_CSV = Path(os.getenv("TABLERO_CSV_DIR", RAIZ / "docs"))
CONFIG = RAIZ / "monitoreo" / "config_alertas.yml"
ROJO, AZUL, GRIS = "#d1495b", "#2e6fbd", "#888888"

st.set_page_config(page_title="Monitoreo ECU 911", layout="wide")


@st.cache_data(ttl=300, show_spinner="Leyendo datos...")
def _cargar():
    return datos.cargar(DIR_CSV)


@st.cache_data(ttl=300, show_spinner="Buscando fechas con predicciones...")
def _fechas_predichas(horizonte: int):
    return datos.fechas_predichas(horizonte)


@st.cache_data(ttl=300, show_spinner="Leyendo predicciones...")
def _predicciones_por_dia(fecha: date, horizonte: int):
    return datos.predicciones_por_dia(fecha, horizonte)


@st.cache_data
def _config():
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def _marcas(orden, alertas, reent):
    """Capas de reglas verticales para alertas y reentrenamientos (vacías si no hay)."""
    capas = []
    if not alertas.empty:
        capas.append(alt.Chart(alertas).mark_rule(color=ROJO, strokeDash=[4, 3], opacity=.7).encode(
            x=alt.X("lote_id:N", sort=orden),
            tooltip=["lote_id", alt.Tooltip("n_alertas", title="alertas"), "severidad_max", "metricas"]))
    if not reent.empty:
        capas.append(alt.Chart(reent).mark_rule(color=AZUL, strokeWidth=2).encode(
            x=alt.X("lote_id:N", sort=orden),
            tooltip=["lote_id", alt.Tooltip("decision", title="reentrenamiento"), "version_challenger",
                     "motivo_disparo"]))
    return capas


def _linea(df, orden, alertas, reent, titulo, banda=None, y_titulo="valor"):
    """df largo (lote_id, metrica, valor)."""
    if df.empty:
        st.info(f"Sin datos para: {titulo}")
        return
    base = alt.Chart(df).encode(x=alt.X("lote_id:N", sort=orden, title="lote"))
    capas = []
    if banda:
        media, piso, techo = banda
        b = pd.DataFrame({"lote_id": orden, "piso": piso, "techo": techo, "media": media})
        capas.append(alt.Chart(b).mark_area(opacity=.15, color=GRIS).encode(
            x=alt.X("lote_id:N", sort=orden), y="piso:Q", y2="techo:Q"))
        capas.append(alt.Chart(b).mark_line(color=GRIS, strokeDash=[2, 2]).encode(
            x=alt.X("lote_id:N", sort=orden), y="media:Q"))
    capas.append(base.mark_line(point=True).encode(
        y=alt.Y("valor:Q", title=y_titulo), color=alt.Color("metrica:N", title=None),
        tooltip=["lote_id", "metrica", "valor"]))
    st.subheader(titulo)
    st.altair_chart(alt.layer(*capas, *_marcas(orden, alertas, reent)).properties(height=260), width="stretch")


def _mostrar_predicciones(horizonte: int):
    st.subheader("Pronóstico de demanda alta por cantón")
    st.caption("Predicciones registradas en Snowflake durante la simulación de producción.")
    try:
        fechas = _fechas_predichas(horizonte)
        if not fechas:
            st.info(f"Todavía no hay predicciones registradas a {horizonte} días.")
            return
        fecha = st.selectbox("Día pronosticado", fechas, format_func=lambda d: d.strftime("%d/%m/%Y"),
                             key=f"dia_pronosticado_{horizonte}")
        predicciones = _predicciones_por_dia(fecha, horizonte)
    except Exception as e:
        st.error(f"No se pudieron consultar las predicciones en Snowflake ({type(e).__name__}).")
        return
    if predicciones.empty:
        st.info("No hay predicciones para ese día y horizonte.")
        return

    referencia = fecha - timedelta(days=horizonte)
    c1, c2 = st.columns(2)
    c1.metric("Cantones evaluados", len(predicciones))
    c2.metric("Cantones con alerta", int(predicciones["decision"].eq("alertar").sum()))
    st.caption(f"Datos de referencia del {referencia:%d/%m/%Y} · horizonte de {horizonte} días.")
    if st.checkbox("Mostrar solo cantones con alerta"):
        predicciones = predicciones[predicciones["decision"].eq("alertar")]
    st.dataframe(
        predicciones,
        column_config={
            "cod_canton": "Código",
            "canton": "Cantón",
            "probabilidad_pct": st.column_config.NumberColumn("Probabilidad (%)", format="%.1f"),
            "decision": "Decisión",
        },
        column_order=["canton", "probabilidad_pct", "decision", "cod_canton"],
        hide_index=True,
        width="stretch",
    )


def main():
    st.title("Monitoreo del modelo de ECU 911 en producción simulada")
    with st.sidebar:
        h = st.radio("Horizonte (días)", [3, 7], horizontal=True)
        if st.button("Recargar datos"):
            st.cache_data.clear()
            st.rerun()

    cabecera = st.container()
    t_sis, t_mod, t_der, t_ev, t_dia = st.tabs(
        ["Sistema", "Modelo", "Deriva", "Alertas y reentrenamientos", "Predicciones por día"],
        on_change="rerun",
    )
    if t_dia.open:
        with t_dia:
            _mostrar_predicciones(h)
        return

    try:
        d, fuente = _cargar()
    except RuntimeError as e:
        st.error(str(e))
        st.stop()
    mon, ale, ree = d["monitoreo"], d["alertas"], d["reentrenamientos"]
    with st.sidebar:
        st.markdown(f"<span style='color:{ROJO}'>- - -</span> lote con alerta disparada<br>"
                    f"<span style='color:{AZUL}'>&#9473;</span> reentrenamiento (ver decisión)",
                    unsafe_allow_html=True)
    orden = datos.orden_lotes(mon[mon["h"] == h])
    if not orden:
        st.warning("No hay métricas para este horizonte todavía.")
        st.stop()
    al, re_ = datos.marcas_alertas(ale, h), datos.marcas_reentrenamientos(ree, h)
    with cabecera:
        st.caption(f"Fuente de datos: {fuente}")
        c1, c2, c3 = st.columns(3)
        c1.metric("Lotes procesados", len(orden))
        c2.metric("Lotes con alerta", len(al))
        c3.metric("Reentrenamientos", len(re_))

    with t_sis:
        lat = datos.serie(mon, h, "sistema", ["latencia_p50_ms", "latencia_p95_ms"])
        _linea(lat, orden, al, re_, "Latencia por lote (ms)", y_titulo="ms")
        err = datos.serie(mon, h, "sistema", ["tasa_4xx", "tasa_5xx"])
        _linea(err, orden, al, re_, "Tasa de errores 4xx / 5xx", y_titulo="tasa")
        vol = datos.serie(mon, h, "sistema", ["solicitudes", "filas_enviadas"])
        _linea(vol, orden, al, re_, "Volumen por lote (solicitudes y filas enviadas)", y_titulo="cantidad")
    with t_mod:
        pr = datos.serie(mon, h, "desempeno", ["pr_auc"])
        _linea(pr, orden, al, re_, "PR-AUC por lote vs. CV (media ± 2 desv.)",
               banda=datos.banda_cv(_config(), h), y_titulo="PR-AUC")
        dl = datos.desempeno_largo(mon, h)
        if dl.empty:
            st.info("Sin datos de desempeño (los lotes maduran h días después).")
        else:
            st.subheader("Falsos negativos por lote: modelo vs. regla vs. no hacer nada")
            ch = alt.Chart(dl).mark_bar().encode(
                x=alt.X("lote_id:N", sort=orden, title="lote"), y=alt.Y("fn:Q", title="FN"),
                xOffset="estrategia:N", color=alt.Color("estrategia:N", title=None),
                tooltip=["lote_id", "estrategia", "fn", alt.Tooltip("alertas", title="alertas emitidas")])
            st.altair_chart(alt.layer(ch, *_marcas(orden, al, re_)).properties(height=280), width="stretch")
            st.caption("Cada estrategia se lee junto a su costo: número de alertas emitidas.")
            tab = dl.pivot(index="lote_id", columns="estrategia", values=["fn", "alertas"]).sort_index()
            tab.columns = [f"{'FN' if a == 'fn' else 'Alertas'} - {b}" for a, b in tab.columns]
            st.dataframe(tab, width="stretch")
        ta = datos.serie(mon, h, "modelo", ["tasa_alertas"])
        _linea(ta, orden, al, re_, "Tasa de alertas del modelo", y_titulo="tasa")
        _linea(datos.serie(mon, h, "modelo", ["psi_probabilidad"]), orden, al, re_,
               "PSI de la probabilidad predicha", y_titulo="PSI")
    with t_der:
        m = datos.psi_matriz(mon, h)
        if m.empty:
            st.info("Sin PSI por variable.")
        else:
            cfg = _config()["psi"]
            cal = [c for c in m.columns if c in cfg["excluir_alerta"]]
            st.caption(f"Umbrales PSI: {cfg['media']} (media) / {cfg['alta']} (alta). Variables de calendario "
                       f"(informativas, no disparan alerta): {', '.join(cal) or 'ninguna'}.")
            elegidas = st.multiselect("Variables", list(m.columns), default=[c for c in m.columns if c not in cal][:5])
            largo = m[elegidas].reset_index().melt("lote_id", var_name="metrica", value_name="valor")
            _linea(largo.dropna(), orden, al, re_, "PSI por variable y lote", y_titulo="PSI")
            hm = m.reset_index().melt("lote_id", var_name="feature", value_name="psi")
            hm["tipo"] = hm["feature"].map(lambda f: "calendario (informativa)" if f in cal else "alerta")
            orden_f = sorted(m.columns, key=lambda f: (f in cal, f))
            st.subheader("Mapa de calor lote x variable")
            heat = alt.Chart(hm).mark_rect().encode(
                x=alt.X("lote_id:N", sort=orden, title="lote"), y=alt.Y("feature:N", sort=orden_f, title=None),
                color=alt.Color("psi:Q", scale=alt.Scale(domain=[0, cfg["media"], cfg["alta"], 1],
                                                          range=["#f1f1f1", "#f6d98b", "#d1495b", "#6b1d2a"], clamp=True)),
                tooltip=["lote_id", "feature", alt.Tooltip("psi", format=".3f"), "tipo"])
            st.altair_chart(heat.properties(height=max(200, 18 * len(orden_f))), width="stretch")
    with t_ev:
        st.subheader("Alertas disparadas")
        a = ale[(ale["h"] == h) & ale["disparada"]].sort_values("ts", ascending=False)
        st.dataframe(a.drop(columns=["disparada"]), width="stretch", hide_index=True)
        st.subheader("Reentrenamientos")
        st.dataframe(ree[ree["h"] == h].sort_values("ts", ascending=False), width="stretch", hide_index=True)


main()
