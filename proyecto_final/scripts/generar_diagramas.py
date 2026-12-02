"""Genera los diagramas y figuras de comunicación del proyecto (sin servicios, solo matplotlib).

    python scripts/generar_diagramas.py

Salidas:
- docs/arquitectura.png: arquitectura de punta a punta (fuente -> capas -> OBT -> modelo -> API ->
  simulación -> monitoreo -> reentrenamiento), un solo diagrama simple.
- docs/modelo_dimensional.png: star schema de la capa GOLD (mismo contenido que docs/modelo_dimensional.md).
- docs/figuras/presentacion_flujo.png: el flujo en lenguaje del patrocinador (diagrama de la presentación).
- docs/figuras/presentacion_resultado.png: resultado de negocio en la simulación, leído de
  docs/evaluacion_resumen.csv (lotes con target maduro, filas `tipo == "total"`).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
DOCS = RAIZ / "docs"

TINTA = "#191919"
TINTA_2 = "#555555"
GRIS_BORDE = "#9a9a9a"
# Colores por "zona" del diagrama (relleno muy claro; la identidad la da el texto, no el color)
ZONAS = {
    "fuente": "#eeeeee",
    "datos": "#e3effb",    # azul claro: pipeline de datos (PSet 2)
    "modelo": "#fde9de",   # naranja claro: experimentación (PSet 3)
    "servicio": "#ddf5ee", # aqua claro: servicio y operación (PSet 4)
    "monitoreo": "#fdf1d6",
}
AZUL, NARANJA, AQUA, GRIS = "#257de0", "#f47230", "#00b894", "#7a7a7a"


def _caja(ax, x, y, w, h, titulo, detalle="", zona="datos", tam=9.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=ZONAS[zona], ec=GRIS_BORDE, lw=1.0))
    if detalle:
        ax.text(x + w / 2, y + h * 0.66, titulo, ha="center", va="center", fontsize=tam,
                fontweight="bold", color=TINTA)
        ax.text(x + w / 2, y + h * 0.30, detalle, ha="center", va="center", fontsize=tam - 2.2,
                color=TINTA_2, linespacing=1.15)
    else:
        ax.text(x + w / 2, y + h / 2, titulo, ha="center", va="center", fontsize=tam,
                fontweight="bold", color=TINTA)


def _flecha(ax, a, b, texto="", estilo="-|>", color=TINTA_2, rad=0.0, ls="-", desplaz=(0, 0.12)):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=estilo, mutation_scale=11, color=color, lw=1.2,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=2, shrinkB=2))
    if texto:
        ax.text((a[0] + b[0]) / 2 + desplaz[0], (a[1] + b[1]) / 2 + desplaz[1], texto, ha="center",
                va="bottom", fontsize=7, color=TINTA_2, style="italic")


def arquitectura() -> Path:
    fig, ax = plt.subplots(figsize=(15, 7.2))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 7.45)
    ax.axis("off")

    # Bandas de fondo (qué PSet construyó cada parte)
    for y0, h, txt in [(5.0, 2.0, "Datos (PSet 2) — Kestra + dbt + Spark sobre Snowflake"),
                       (2.65, 2.15, "Modelo (PSet 3) — notebooks 01–05 + MLflow"),
                       (0.1, 2.35, "Producción simulada (PSet 4) — API, Kestra, monitoreo, reentrenamiento")]:
        ax.add_patch(FancyBboxPatch((0.1, y0), 14.8, h, boxstyle="round,pad=0,rounding_size=0.1",
                                    fc="#fafafa", ec="#dddddd", lw=0.8))
        ax.text(0.25, y0 + h - 0.12, txt, ha="left", va="top", fontsize=8.5, color=TINTA_2)

    # --- Fila de datos
    y = 5.35
    w = 2.55
    filas_datos = [
        ("Fuente", "datosabiertos.gob.ec\nCSV/XLSX mensual (ECU 911)", "fuente"),
        ("Raw / Bronze", "Kestra ingest_month\nCOPY INTO idempotente\nretries + backfill", "datos"),
        ("Silver", "dbt: limpieza, DPA,\nfechas, calidad\n(17.7 M filas fuente)", "datos"),
        ("Gold", "dbt: star schema\nhecho cantón-día\n+ 2 dimensiones", "datos"),
        ("OBT", "Spark: lags, medias,\nferiados t+3/t+7\n(Snowflake ECU911.OBT)", "datos"),
    ]
    for i, (tit, det, zona) in enumerate(filas_datos):
        x = 0.3 + i * (w + 0.4)
        _caja(ax, x, y, w, 1.2, tit, det, zona)
        if i:
            _flecha(ax, (x - 0.4, y + 0.6), (x, y + 0.6))

    # --- Fila de modelo
    y = 2.95
    _caja(ax, 0.3, y, 2.1, 1.2, "Snapshot OBT", "parquet + SHA-256\ncorte 2026-08-31", "modelo")
    _caja(ax, 2.8, y, 2.3, 1.2, "EDA, features, CV", "src/datos.py, src/pipeline.py\nCV temporal, P90 de train\nOptuna (tuning)", "modelo")
    _caja(ax, 5.5, y, 2.4, 1.2, "MLflow Model Registry", "ecu911-t3/t7-modelo\nalias champion / challenger\n(run_id, snapshot, firma)", "modelo")
    _caja(ax, 8.6, y, 2.5, 1.2, "GitHub Actions", "ci.yml: pytest + imagen\ncd.yml: imagen a GHCR\n(el código, no el modelo)", "fuente")
    _caja(ax, 11.8, y, 2.85, 1.2, "Tablero Streamlit", "lee ECU911.PRODUCCION:\nsistema, modelo, deriva,\nalertas y reentrenamientos", "monitoreo")
    _flecha(ax, (12.1, 5.35), (1.35, 4.15), "", rad=0.06)
    _flecha(ax, (2.4, y + 0.6), (2.8, y + 0.6))
    _flecha(ax, (5.1, y + 0.6), (5.5, y + 0.6))

    # --- Fila de producción
    y = 0.45
    w = 2.05
    filas_prod = [
        ("Lotes semanales", "OBT mar–oct 2026 en\nPRODUCCION.LOTES; target\naparte (LOTES_TARGET)", "datos"),
        ("Kestra\nproduccion_lotes", "envía el lote a la API;\nune el target maduro", "servicio"),
        ("API FastAPI", "/salud /modelo /predecir\nvalida, umbral, acción,\nrespaldo; PREDICCIONES", "servicio"),
        ("Kestra monitoreo", "sistema, modelo, datos\nPSI, desempeño\nMONITOREO, ALERTAS", "monitoreo"),
        ("Kestra\nreentrenamiento", "ventana con peso\nreciente; challenger\nvs champion", "servicio"),
        ("PAUSA: persona", "aprueba o rechaza;\nsi aprueba, mueve\nel alias champion", "fuente"),
    ]
    xs = []
    for i, (tit, det, zona) in enumerate(filas_prod):
        x = 0.3 + i * (w + 0.4)
        xs.append(x)
        _caja(ax, x, y, w, 1.45, tit, det, zona)
        if i:
            _flecha(ax, (x - 0.4, y + 0.72), (x, y + 0.72))
    # API carga el champion por alias; reentrenamiento registra challenger; CD publica la imagen
    _flecha(ax, (6.2, 2.95), (xs[2] + 1.2, 1.9), "champion (caché 30 s)", color=NARANJA, desplaz=(-0.95, -0.05))
    _flecha(ax, (xs[4] + 0.9, 1.9), (7.6, 2.95), "challenger", color=NARANJA, desplaz=(0.55, -0.15))
    _flecha(ax, (9.2, 2.95), (xs[2] + 1.9, 1.9), "imagen", color=GRIS, ls=":", desplaz=(0.6, 0.1))
    ax.text(xs[3] + w + 0.2, y + 0.85, "desempeño o\ncalendario", ha="center", va="bottom", fontsize=6.5,
            color=TINTA_2, style="italic")

    ax.text(7.5, 7.12, "Arquitectura de punta a punta — ECU 911: alerta de demanda alta por cantón (t+3 y t+7)",
            ha="center", va="bottom", fontsize=12, fontweight="bold", color=TINTA)
    salida = DOCS / "arquitectura.png"
    fig.savefig(salida, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return salida


def _tabla(ax, x, y_top, w, titulo, filas, zona, nota=""):
    alto_fila = 0.27
    h = alto_fila * (len(filas) + 1) + 0.15
    y = y_top - h
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc="white", ec=GRIS_BORDE, lw=1.1))
    ax.add_patch(FancyBboxPatch((x, y_top - alto_fila - 0.05), w, alto_fila + 0.05,
                                boxstyle="round,pad=0.02,rounding_size=0.06", fc=ZONAS[zona], ec=GRIS_BORDE, lw=1.1))
    ax.text(x + w / 2, y_top - alto_fila / 2 - 0.03, titulo, ha="center", va="center", fontsize=10.5,
            fontweight="bold", color=TINTA)
    for i, (clave, col, tipo) in enumerate(filas):
        yy = y_top - alto_fila * (i + 1.5) - 0.07
        ax.text(x + 0.12, yy, clave, ha="left", va="center", fontsize=7.5, fontweight="bold",
                color=AZUL if clave else TINTA)
        ax.text(x + (0.75 if any("FK" in f[0] for f in filas) else 0.45), yy, col, ha="left", va="center", fontsize=8.2, color=TINTA)
        ax.text(x + w - 0.1, yy, tipo, ha="right", va="center", fontsize=7.3, color=TINTA_2)
    if nota:
        ax.text(x + w / 2, y - 0.12, nota, ha="center", va="top", fontsize=8, color=TINTA_2, style="italic")
    return x, y, h


def modelo_dimensional() -> Path:
    fig, ax = plt.subplots(figsize=(13, 5.1))
    ax.set_xlim(0, 13)
    ax.set_ylim(1.1, 6.2)
    ax.axis("off")

    canton = [("PK", "cod_canton", "varchar (DPA, 4 díg.)"), ("", "canton", "varchar"),
              ("", "cod_provincia", "varchar"), ("", "provincia", "varchar"),
              ("", "region", "Costa/Sierra/Amazonía/…"), ("", "es_zona_no_delimitada", "boolean")]
    hecho = [("PK FK", "cod_canton", "varchar"), ("PK FK", "fecha", "date"),
             ("", "n_emergencias", "int (0 si no hubo)"), ("", "n_seguridad_ciudadana", "int"),
             ("", "n_gestion_sanitaria", "int"), ("", "n_transito_movilidad", "int"),
             ("", "n_servicios_municipales", "int"), ("", "n_gestion_siniestros", "int"),
             ("", "n_servicio_militar", "int"), ("", "n_gestion_riesgos", "int"), ("", "n_sin_servicio", "int")]
    fecha = [("PK", "fecha", "date"), ("", "anio, mes, periodo", "int, int, YYYY-MM"),
             ("", "dia_semana, nombre_dia", "1=lunes … 7"), ("", "es_fin_de_semana", "boolean"),
             ("", "es_feriado, nombre_feriado", "seed dbt"), ("", "es_periodo_anomalo", "2024-01, 2026-10")]

    _tabla(ax, 0.3, 5.3, 3.5, "DIM_CANTON", canton, "modelo", "224 filas · geografía vigente (sin SCD)")
    _tabla(ax, 4.6, 5.9, 3.9, "FCT_EMERGENCIAS_CANTON_DIA", hecho, "datos",
           "Grano: 1 fila = 1 cantón × 1 día (date spine con ceros)")
    _tabla(ax, 9.1, 5.3, 3.75, "DIM_FECHA", fecha, "monitoreo", "2,191 filas · 2021-01-01 → 2026-12-31")

    _flecha(ax, (3.8, 4.6), (4.6, 4.6), "1 : N", estilo="-", color=TINTA, desplaz=(0, 0.05))
    _flecha(ax, (9.1, 4.6), (8.5, 4.6), "1 : N", estilo="-", color=TINTA, desplaz=(0, 0.05))

    ax.text(6.5, 1.45, "Histórico del PSet 2: 224 × 1,888 días = 422,912 filas (jul-2021 → ago-2026); "
            "producción (PSet 4) agrega sep–oct 2026.\nLa OBT (Spark) une el hecho con ambas dimensiones y conserva el mismo grano.",
            ha="center", va="center", fontsize=8.5, color=TINTA_2)
    fig.suptitle("Modelo dimensional de la capa GOLD (star schema)", fontsize=12.5, fontweight="bold",
                 y=0.98, color=TINTA)
    salida = DOCS / "modelo_dimensional.png"
    fig.savefig(salida, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return salida


def flujo_patrocinador() -> Path:
    fig, ax = plt.subplots(figsize=(12, 3.0))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 3)
    ax.axis("off")
    pasos = [("Datos públicos\ndel ECU 911", "emergencias por\ncantón y día", "fuente"),
             ("Modelo", "probabilidad de un día\nde demanda alta\nen 3 y 7 días", "modelo"),
             ("Alerta", "lista de cantones\npara revisar", "servicio"),
             ("Responsable\noperativo", "revisa y decide\nsi coordina\nde forma preventiva", "servicio"),
             ("Vigilancia", "cada semana: ¿sigue\nanticipando? ¿a todos\nlos cantones?", "monitoreo")]
    w, gap = 2.0, 0.42
    for i, (tit, det, zona) in enumerate(pasos):
        x = 0.2 + i * (w + gap)
        _caja(ax, x, 0.55, w, 2.0, tit, det, zona, tam=11)
        if i:
            _flecha(ax, (x - gap, 1.55), (x, 1.55))
    ax.text(6.0, 0.2, "El modelo recomienda; la persona decide. Si algo falla, se vuelve a la regla actual con un interruptor.",
            ha="center", va="center", fontsize=9.5, color=TINTA_2, style="italic")
    salida = DOCS / "figuras" / "presentacion_flujo.png"
    fig.savefig(salida, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return salida


def resultado_negocio() -> Path:
    e = pd.read_csv(DOCS / "evaluacion_resumen.csv")
    t = e[(e["tipo"] == "total") & (e["h"] == 3)]
    pos = t["positivos"].sum()
    anticipados = {
        "Sin modelo\n(no hacer nada)": 0,
        "Regla actual\n(promedio de 4 semanas)": pos - t["fn_regla"].sum(),
        "Modelo, mismas alertas\nque la regla": pos - t["fn_modelo_igual_alertas_regla"].sum(),
        "Modelo con su umbral\n(≈2 veces más alertas)": pos - t["fn_modelo"].sum(),
    }
    alertas = [0, t["alertas_regla"].sum(), t["alertas_regla"].sum(), t["alertas_modelo"].sum()]
    pct = [100 * v / pos for v in anticipados.values()]
    colores = [GRIS, NARANJA, AQUA, AZUL]

    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    barras = ax.barh(list(anticipados.keys())[::-1], pct[::-1], color=colores[::-1], height=0.62)
    for b, p, n, a in zip(barras, pct[::-1], list(anticipados.values())[::-1], alertas[::-1]):
        ax.text(b.get_width() + 0.5, b.get_y() + b.get_height() / 2,
                f"{p:.1f} %  ({int(n):,} días; {int(a):,} alertas)", va="center",
                fontsize=12.5, color=TINTA)
    ax.set_xlim(0, 62)
    ax.set_xlabel(f"% de los {int(pos):,} días de demanda alta anticipados\n(aviso a 3 días, 35 semanas, mar–oct 2026)",
                  color=TINTA_2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#cccccc")
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(colors=TINTA, labelsize=12.5)
    ax.grid(axis="x", color="#eeeeee")
    ax.set_axisbelow(True)
    fig.tight_layout()
    salida = DOCS / "figuras" / "presentacion_resultado.png"
    fig.savefig(salida, dpi=200, facecolor="white")
    plt.close(fig)
    return salida


def main() -> None:
    for f in (arquitectura, modelo_dimensional, flujo_patrocinador, resultado_negocio):
        print(f())


if __name__ == "__main__":
    main()
