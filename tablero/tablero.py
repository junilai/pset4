"""Tablero técnico Streamlit, disponible solo en la red interna del Compose."""
import os
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="ECU 911 · Monitoreo técnico", layout="wide")
st.title("Monitoreo técnico")
st.caption("ECU 911 · Indicadores por lote")
try:
    r = requests.get("http://api:8000/interno/metricas",
                     headers={"Authorization": f"Bearer {os.environ['METRICS_TOKEN']}"}, timeout=15)
    r.raise_for_status()
    data = r.json()
except (requests.RequestException, KeyError, ValueError):
    st.warning("El servicio de métricas todavía no está disponible.")
    st.stop()

if not data["lotes"]:
    st.info("Los resultados aparecerán luego de monitorear el primer lote.")
    st.stop()
marcas = {x["lote"] for x in data["alertas"]}
revisiones = {x["lote"] for x in data["reentrenamientos"]}
tablero = pd.DataFrame([{"lote": x["lote"],
            "periodo": " · ".join([x["lote"], *(["Alerta"] if x["lote"] in marcas else []),
                                   *(["Revisión"] if x["lote"] in revisiones else [])]),
            **x["sistema"], **x["desempeno"],
            "inducido": x["inducido"], "diagnostico": x["diagnostico"],
            "version": x["version"]} for x in sorted(data["lotes"], key=lambda x: x["desde"])])
cupo = st.toggle("Comparar con el cupo de alertas de la regla")
modelo = "fn_modelo_cupo" if cupo else "fn_modelo"
if modelo in tablero and tablero[modelo].notna().any():
    st.line_chart(tablero, x="periodo", y=[modelo, "fn_baseline"])
else:
    st.info("Esta comparación se muestra al completar las etiquetas y puntuaciones del lote.")
if "prevalencia" in tablero and tablero["prevalencia"].notna().any():
    st.line_chart(tablero, x="periodo", y=["pr_auc", "prevalencia"])
st.dataframe(tablero, hide_index=True)
lote = st.selectbox("Lote para inspeccionar", data["lotes"], format_func=lambda x: x["lote"])
st.bar_chart(lote["histograma"], x_label="Decil de probabilidad")
st.dataframe(lote["deriva"], hide_index=True)
st.subheader("Alertas y reentrenamientos")
st.dataframe(data["alertas"], hide_index=True)
st.dataframe(data["reentrenamientos"], hide_index=True)
