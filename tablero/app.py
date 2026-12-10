"""
Tablero de monitoreo lote a lote (sección 6.4). Lee ML.MONITOREO, ML.ALERTAS y ML.PREDICCIONES de
Snowflake y las corridas de reentrenamiento de MLflow.

Ejecutar:  streamlit run tablero/app.py      (en docker compose: http://localhost:8501)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import snowflake_io as sf          # noqa: E402
from src.datos import _cargar_env           # noqa: E402

_cargar_env()
st.set_page_config(page_title="ECU 911 · Monitoreo del modelo", layout="wide")


@st.cache_data(ttl=30, show_spinner=False)
def cargar():
    mon = sf.leer(f"SELECT * FROM {sf.ESQUEMA}.MONITOREO")
    ale = sf.leer(f"SELECT * FROM {sf.ESQUEMA}.ALERTAS")
    vol = sf.leer(f"SELECT LOTE, MODELO_VERSION, RESPALDO, COUNT(*) AS N FROM {sf.ESQUEMA}.PREDICCIONES "
                  f"GROUP BY 1, 2, 3")
    return mon, ale, vol


@st.cache_data(ttl=30, show_spinner=False)
def reentrenamientos() -> pd.DataFrame:
    try:
        import mlflow
        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"))
        r = mlflow.search_runs(experiment_names=["ecu911-alta-demanda"], filter_string="tags.fase = 'reentrenamiento'")
        if r.empty:
            return r
        out = pd.DataFrame({
            "lote_disparo": r["tags.lote_evaluacion"].astype(int) + 1,
            "lote_evaluacion": r["tags.lote_evaluacion"].astype(int),
            "motivo": r["tags.motivo_disparo"], "recomendacion": r["tags.recomendacion"],
            "decision": r.get("tags.decision", pd.Series(["pendiente"] * len(r))).fillna("pendiente"),
            "champion_pr_auc": r["metrics.eval_champion_pr_auc"], "challenger_pr_auc": r["metrics.eval_challenger_pr_auc"],
            "champion_red_fn": r["metrics.eval_champion_reduccion_fn"],
            "challenger_red_fn": r["metrics.eval_challenger_reduccion_fn"], "run_id": r["run_id"]})
        return out.sort_values("lote_disparo")
    except Exception as e:                    # MLflow apagado: el tablero sigue con Snowflake
        st.sidebar.warning(f"MLflow no disponible: {e}")
        return pd.DataFrame()


def serie(mon: pd.DataFrame, tipo: str, metricas: list[str], feature=None) -> pd.DataFrame:
    d = mon[(mon["tipo"] == tipo) & (mon["metrica"].isin(metricas))]
    if feature is not None:
        d = d[d["feature"] == feature]
    return d[["lote", "periodo", "metrica", "valor"]].sort_values("lote")


def lineas(df: pd.DataFrame, titulo: str, formato: str = ".2f", reglas: pd.DataFrame | None = None,
           marcas: list[int] | None = None, alto: int = 230):
    base = alt.Chart(df).encode(x=alt.X("lote:O", title="Lote"),
                                y=alt.Y("valor:Q", title=None, axis=alt.Axis(format=formato)),
                                color=alt.Color("metrica:N", title=None, legend=alt.Legend(orient="bottom")),
                                tooltip=["lote", "periodo", "metrica", alt.Tooltip("valor:Q", format=".4f")])
    capas = [base.mark_line(point=True)]
    if reglas is not None and not reglas.empty:
        capas.append(alt.Chart(reglas).mark_rule(strokeDash=[5, 4], color="#b5452d")
                     .encode(y="valor:Q", tooltip=["nombre", "valor"]))
    if marcas:
        capas.append(alt.Chart(pd.DataFrame({"lote": marcas})).mark_rule(color="#7a5af5", strokeWidth=6, opacity=0.18)
                     .encode(x="lote:O"))
    st.altair_chart(alt.layer(*capas).properties(title=titulo, height=alto), use_container_width=True)


mon, ale, vol = cargar()
rt = reentrenamientos()
st.title("ECU 911 · Monitoreo del modelo de alta demanda (t+3)")
if mon.empty:
    st.info("Aún no hay lotes procesados. Ejecutar el flujo ecu911.produccion_lotes en Kestra.")
    st.stop()

lotes_alerta = sorted(ale["lote"].dropna().astype(int).unique()) if not ale.empty else []
lotes_reent = rt["lote_evaluacion"].tolist() if not rt.empty else []
c = st.columns(5)
c[0].metric("Lotes predichos", int(mon.loc[mon["tipo"] == "modelo", "lote"].nunique()))
c[1].metric("Lotes con target", int(mon.loc[mon["tipo"] == "desempeno", "lote"].nunique()))
c[2].metric("Alertas", len(ale))
c[3].metric("Reentrenamientos", len(rt))
c[4].metric("Versiones de modelo usadas", ", ".join(f"v{int(v)}" for v in sorted(vol["modelo_version"].dropna().unique())) or "-")
st.caption("Franja violeta = lote evaluado en un reentrenamiento. Línea roja punteada = umbral de alerta.")

st.header("Resultado de negocio")
neg = serie(mon, "desempeno", ["costo", "costo_regla", "costo_nada"])
neg["metrica"] = neg["metrica"].map({"costo": "Modelo", "costo_regla": "Regla estacional", "costo_nada": "No actuar"})
lineas(neg, "Costo de errores por lote (5·FN + FP; menor es mejor)", ",.0f", marcas=lotes_reent)
a1, a2 = st.columns(2)
with a1:
    lineas(serie(mon, "desempeno", ["ahorro_vs_regla", "ahorro_vs_nada"]), "Ahorro de costo", ".0%",
           reglas=pd.DataFrame({"nombre": ["umbral sin_ahorro"], "valor": [0.005]}), marcas=lotes_reent)
with a2:
    lineas(serie(mon, "desempeno", ["pr_auc"]), "PR-AUC por lote (cuando llega el target)", ".2f",
           reglas=pd.DataFrame({"nombre": ["media CV", "media CV - 2 sd"], "valor": [0.1737, 0.0935]}),
           marcas=lotes_reent)

st.header("Modelo")
m1, m2 = st.columns(2)
with m1:
    lineas(serie(mon, "modelo", ["tasa_alerta", "pct_respaldo"]), "Tasa de alertas y % de respaldo", ".0%",
           reglas=pd.DataFrame({"nombre": ["mín", "máx"], "valor": [0.01, 0.30]}), marcas=lotes_alerta)
with m2:
    lineas(serie(mon, "modelo", ["prob_p10", "prob_p50", "prob_p90", "prob_media"]),
           "Distribución de las probabilidades", ".2f")

st.header("Datos y deriva")
d1, d2 = st.columns(2)
psi = mon[(mon["tipo"] == "deriva") & (mon["metrica"] == "psi") & (mon["detalle"].isna())]
psi = psi[["lote", "periodo", "feature", "valor"]].rename(columns={"feature": "metrica"})
with d1:
    lineas(psi, "PSI por feature vs entrenamiento", ".2f",
           reglas=pd.DataFrame({"nombre": ["moderado", "alto"], "valor": [0.10, 0.25]}), alto=300)
with d2:
    calidad = mon[(mon["tipo"] == "datos") & mon["metrica"].isin(["pct_faltantes", "pct_fuera_rango"])]
    calidad = calidad.groupby(["lote", "periodo", "metrica"], as_index=False)["valor"].max()
    lineas(calidad, "Calidad de datos (máximo entre features)", ".1%", alto=300)

st.header("Sistema")
s1, s2 = st.columns(2)
with s1:
    lineas(serie(mon, "sistema", ["latencia_p50_ms", "latencia_p95_ms"]), "Latencia por solicitud (ms)", ",.0f")
with s2:
    lineas(serie(mon, "sistema", ["tasa_4xx", "tasa_5xx"]), "Tasa de errores", ".1%")

st.header("Alertas")
if ale.empty:
    st.success("Sin alertas.")
else:
    st.dataframe(ale.sort_values(["lote", "severidad"])[
        ["lote", "periodo", "severidad", "alerta", "metrica", "feature", "valor", "umbral", "destinatario", "accion",
         "dispara_reentrenamiento"]], use_container_width=True, hide_index=True)

st.header("Reentrenamientos")
if rt.empty:
    st.info("Sin reentrenamientos registrados en MLflow.")
else:
    st.dataframe(rt, use_container_width=True, hide_index=True)

diag = mon[mon["tipo"] == "diagnostico"][["lote", "periodo", "nivel", "detalle"]].sort_values("lote")
st.header("Diagnóstico por lote")
st.dataframe(diag.rename(columns={"nivel": "diagnóstico", "detalle": "acción"}), use_container_width=True,
             hide_index=True)
