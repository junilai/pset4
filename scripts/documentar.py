"""Genera las dos entregas PDF y las figuras consumidas por los notebooks."""
from pathlib import Path
import json
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from reportlab.pdfgen import canvas
from sklearn.metrics import average_precision_score

OUT = Path("docs")
TEAM = "Tierra_Rodriguez_Rodriguez_Cadena_Jarrin"
INK = "#142D3C"
TEAL = "#007E68"
GOLD = "#AD782D"
MUTED = "#4D616C"
LIGHT = "#EDF5F2"
WHITE = "#FFFFFF"
PX = 555


def entero(x):
    return f"{int(x):,}".replace(",", ".")


def dec(x, k=3):
    return f"{x:.{k}f}".replace(".", ",")


def pct(x):
    return dec(x * 100, 1) + "%"


def dibujar(datos):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelcolor": INK, "text.color": INK})
    lotes = [r["lote"] for r in datos]
    x = np.arange(len(lotes))
    fig, ax = plt.subplots(figsize=(10, 3.7), layout="constrained")
    ax.axvspan(7.52, 8.49, color="#F6E9D7", zorder=0)
    ax.bar(x-.23, [r["desempeno.fn_modelo"] for r in datos], width=.22, label="Modelo", color=TEAL)
    ax.bar(x, [r["desempeno.fn_baseline"] for r in datos], width=.22, label="Regla estacional", color=GOLD)
    ax.bar(x+.23, [r["desempeno.fn_no_actuar"] for r in datos], width=.22, label="Sin alertas", color="#7894A1")
    ax.plot(x, [r["desempeno.fn_modelo_cupo"] for r in datos], marker="D", markersize=4, linestyle=":",
            color=INK, label="Modelo con cupo igual", zorder=4)
    ax.set_xticks(x, [*lotes[:-1], "L09\nPrueba de estrés"])
    ax.set_ylabel("Picos sin aviso")
    ax.set_ylim(0, max(r["desempeno.fn_no_actuar"] for r in datos)*1.16)
    ax.legend(loc="upper left", ncol=2, frameon=False)
    ax.grid(axis="y", alpha=.22)
    ax.set_axisbelow(True)
    fig.savefig(OUT/"negocio.png", dpi=190, facecolor="white")
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True, layout="constrained")
    for ax in axes:
        ax.axvspan(7.54, 8.46, color="#F6E9D7", zorder=0)
        ax.grid(axis="y", alpha=.24)
    psi = [max(d["psi"] for d in r["deriva"] if d["feature"] in {"prom_4_mismo_dia","tendencia_7_28","lag_7d","media_prev_7d"}) for r in datos]
    axes[0].plot(x, psi, color=TEAL, marker="o", label="Máximo PSI, señales críticas")
    axes[0].axhline(.25, color=GOLD, linestyle="--", label="Umbral de alerta 0,25")
    axes[1].plot(x, [r["desempeno.precision"] for r in datos], marker="o", color=TEAL, label="Precisión de las alertas")
    axes[1].axhline(.20, color=GOLD, linestyle="--", label="Piso operativo 20%")
    axes[1].set_xticks(x, lotes)
    axes[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    for a in axes:
        a.legend(frameon=False, loc="upper left")
    fig.savefig(OUT/"deriva_operativa.png", dpi=190, facecolor="white")
    plt.close(fig)

    diagrama(OUT/"arquitectura.png", [
        (0.04,.60,"Datos abiertos","Kestra / Bronze"), (.28,.60,"Calidad y agregado","dbt / Silver y Gold"),
        (.52,.60,"OBT cantón-día","Spark / Snowflake"), (.76,.60,"Modelo validado","MLflow Registry"),
        (.04,.20,"Revisión humana","Decisión operativa"), (.28,.20,"Monitoreo","Datos y desempeño"),
        (.52,.20,"Predicción y registro","API / Snowflake"), (.76,.20,"Versión autorizada","Challenger / aprobación"),
    ], [(0,1),(1,2),(2,3),(3,6),(6,5),(5,4),(5,7),(7,3)])
    diagrama(OUT/"modelo_dimensional.png", [
        (.08,.59,"DIM_CANTON","PK cod_canton"), (.08,.22,"DIM_FECHA","PK fecha"),
        (.45,.40,"FCT_EMERGENCIAS","PK cod_canton, fecha"),
    ], [(0,2),(1,2)], widths=[.25,.25,.43], notas=[(.53,.21,"Total y ocho conteos por servicio.\nIncluye días de cero emergencias.")])


def diagrama(destino, nodes, edges, widths=None, notas=()):
    fig, ax = plt.subplots(figsize=(12, 4.0), layout="constrained")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    anchos = widths or [.20]*len(nodes)
    for (x,y,t,s), ancho in zip(nodes, anchos):
        ax.add_patch(FancyBboxPatch((x,y),ancho,.20,boxstyle="round,pad=0.008,rounding_size=0.02",
                                    facecolor=LIGHT,edgecolor="#BBCFC6",linewidth=1))
        ax.text(x+.016,y+.126,t,weight="bold",size=11,color=INK)
        ax.text(x+.016,y+.060,s,size=9,color=MUTED)
    for a,b in edges:
        xa,ya,*_ = nodes[a]; xb,yb,*_ = nodes[b]
        if ya == yb:
            start = (xa+anchos[a]+.008,ya+.10) if xa<xb else (xa-.008,ya+.10)
            stop = (xb-.008,yb+.10) if xa<xb else (xb+anchos[b]+.008,yb+.10)
            bend = .24 if abs(a-b)>1 else 0
        else:
            start = (xa+anchos[a]/2,ya if ya>yb else ya+.208)
            stop = (xb+anchos[b]/2,yb+.208 if ya>yb else yb)
            bend = .12
        ax.annotate("",xy=stop,xytext=start,arrowprops={"arrowstyle":"-|>","lw":1.3,"color":TEAL,
                                                      "connectionstyle":f"arc3,rad={bend}"})
    for x,y,n in notas:
        ax.text(x,y,n,size=10,color=MUTED)
    fig.savefig(destino, dpi=180, facecolor="white")
    plt.close(fig)


def texto(t, kind="body"):
    configs = {"body":(10.4,15,INK,"Helvetica",10), "h2":(14.2,18,TEAL,"Helvetica-Bold",6),
               "small":(8.6,12,MUTED,"Helvetica",8), "title":(25,30,INK,"Helvetica-Bold",14),
               "label":(9,13,TEAL,"Helvetica-Bold",6), "cell":(8.5,11,INK,"Helvetica",0),
               "head":(8.5,11,WHITE,"Helvetica-Bold",0)}
    size, leading, color, font, after = configs[kind]
    return Paragraph(t, ParagraphStyle(kind, fontName=font, fontSize=size, leading=leading,
                                       textColor=colors.HexColor(color), spaceAfter=after))


def tabla(rows, widths):
    t = Table([[texto(escape(str(x)), "head" if i==0 else "cell") for x in r]
               for i,r in enumerate(rows)], colWidths=widths, hAlign="LEFT", repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor(INK)),
                          ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor(LIGHT)]),
                          ("LINEBELOW",(0,0),(-1,-1),.35,colors.HexColor("#CFDED8")),
                          ("VALIGN",(0,0),(-1,-1),"TOP"),("TOPPADDING",(0,0),(-1,-1),7),
                          ("BOTTOMPADDING",(0,0),(-1,-1),7)]))
    return t


def imagen(path,width):
    im = Image(str(path))
    im.drawHeight = im.imageHeight * width / im.imageWidth
    im.drawWidth = width
    im.hAlign = "CENTER"
    return im


def fter(c, d):
    w,h = A4
    c.setFillColor(colors.HexColor(TEAL)); c.rect(0,h-7,w,7,stroke=0,fill=1)
    c.setStrokeColor(colors.HexColor("#C9DCD4")); c.line(47,42,w-47,42)
    c.setFillColor(colors.HexColor(MUTED)); c.setFont("Helvetica",8)
    c.drawString(47,28,"ECU 911 / Proyecto Final de Ciencia de Datos")
    c.drawRightString(w-47,28,f"{d.page}")


def mediciones():
    m = pd.read_csv(OUT/"monitoreo.csv").sort_values("desde")
    m["deriva"] = m.deriva.map(json.loads)
    pred = pd.read_csv(OUT/"predicciones.csv", usecols=["lote","entradas","probabilidad","target","decision","decision_baseline"])
    naturales = set(m.loc[~m.inducido,"lote"])
    limpia = pred[pred.lote.isin(naturales)].copy()
    limpia["region"] = limpia.entradas.map(lambda x: json.loads(x)["region"])
    grupos = []
    for reg, df in limpia.groupby("region", sort=True):
        alerta = df.decision.eq("revisar_refuerzo_preventivo")
        y = df.target.eq(1)
        grupos.append({"region":reg,"filas":len(df),"positivos":int(y.sum()),
                       "pr_auc":float(average_precision_score(y,df.probabilidad)),"tasa_alerta":float(alerta.mean()),
                       "omision_positivos":float((~alerta[y]).mean()),"tasa_prev":float(y.mean())})
    pd.DataFrame(grupos).to_csv(OUT/"subgrupos_naturales.csv",index=False)
    cols = ["fn_modelo","fn_baseline","fn_no_actuar","fp_modelo","fp_baseline"]
    totales = {c:int(m.loc[~m.inducido,"desempeno."+c].sum()) for c in cols}
    estres = json.loads((OUT / "evidencia/kestra_estres_desempeno.json").read_text(encoding="utf-8"))
    return m.to_dict("records"), totales, grupos, estres["decision"]


def cupo_natural():
    semana = pd.read_csv(OUT / "presupuesto_semanal.csv")
    return semana.loc[semana.escenario.eq("natural"), ["alertas_regla", "fn_regla", "fn_modelo_cupo"]].sum()


def memo(lotes,b,grupos,r):
    historia = []
    def page(title, content):
        if historia:
            historia.append(PageBreak())
        historia.extend([texto("PSET 4   /   DESPLIEGUE Y MONITOREO", "label"), texto(title,"title"), *content])
    def p(txt): return texto(txt)
    def h(txt): return texto(txt,"h2")
    natural = len(lotes)-1
    red = 1-b["fn_modelo"]/b["fn_baseline"]
    excess = b["fp_modelo"]-b["fp_baseline"]
    perdido = b["fn_baseline"]-b["fn_modelo"]
    cupo = cupo_natural()
    fixture = json.loads(Path("tests/fixtures/metrica.json").read_text())
    evid = json.loads((OUT/"evidencia/api_rollback.json").read_text(encoding="utf-8"))
    apa = evid["valida"]
    page("Anticipar picos de demanda", [
      texto("ECU 911 / Documento técnico", "h2"),
      p("Jarod Tierra · Felipe Rodríguez · Santiago Rodríguez · Juan Diego Cadena · Miguel Jarrín"),
      p(f"En {natural} lotes naturales, la réplica redujo los picos omitidos de {entero(b['fn_baseline'])} a "
        f"{entero(b['fn_modelo'])}, un {pct(red)}. Habría añadido {entero(excess)} falsos positivos frente a la regla. "
        "La evaluación apoya un piloto con revisión humana y un presupuesto explícito de avisos."),
      h("Formulación y acción"),
      tabla([["Elemento","Decisión final"],
        ["Unidad y target","Cantón-día. Alta demanda cuando el volumen en t+3 supera el P90 del cantón para ese día de la semana."],
        ["Horizonte","Tres días para coordinar turnos. t+7 quedó como sensibilidad del PSet 3."],
        ["Regla habitual","Emitir alerta si el promedio de los cuatro días semanales equivalentes supera su P90."],
        ["Métrica técnica","PR-AUC para priorizar sucesos poco frecuentes."],
        ["Métrica de negocio","Reducción relativa de falsos negativos. Meta de PSet 1: 10% frente a la regla."],
        ["Umbral","0,14057, ajustado por el equipo en el PSet 3. El antecedente de 0,70 se conserva en el anexo."],
        ["Autoridad","La persona responsable revisa y, si corresponde, coordina con las instituciones articuladas."]],
        [114,370]), Spacer(1,12),
      texto("Alcance: simulación retrospectiva. La OBT local contiene datos reales agregados. El modelo del replay se reconstruyó con su propio registro.", "small")
    ])
    page("Arquitectura y patrón de despliegue",[
      imagen(OUT/"arquitectura.png", 492),
      h("Puntuación por lotes al cierre del día"),
      tabla([["Criterio","Evidencia y decisión"],
        ["Tiempo de decisión","La coordinación preventiva de t+3 admite consolidar señales al cierre del día. SLA propuesto: insumo con menos de 24 h de atraso."],
        ["Frecuencia de datos","La fuente pública entrega meses completos. El replay simula datos diarios disponibles al cierre. Un piloto exige un feed diario autorizado."],
        ["Volumen","224 cantones y hasta 224 predicciones por día en el horizonte principal."],
        ["Consecuencia de atraso","Se pierde tiempo para coordinar turnos. Si falta el corte, marcar antigüedad y pasar a regla o revisión humana."],
        ["Cuándo conviene online","Si entra un feed intradía y cambia la decisión dentro del mismo turno, se justificaría re-puntuar con el evento y baja latencia."]],
        [119,365]), Spacer(1,12),
      p("Kestra produce lotes y orquesta la comparación. FastAPI ofrece consulta, persistencia y seguimiento. Snowflake conserva las tablas operativas y MLflow identifica la versión activa. El tablero cruza señales de sistema, modelo y datos.")
    ])
    page("Datos, calidad y modelo dimensional",[
      p("La ingesta versionada del PSet 2 utiliza archivos mensuales, conserva la fuente por período y reemplaza el mes en Bronze para reintentos consistentes. El backfill se invoca por rango. dbt limpia texto y fechas en Silver y materializa el esquema estrella en Gold."),
      imagen(OUT/"modelo_dimensional.png",492),
      tabla([["Revisión histórica","Resultado del PSet 2 y tratamiento"],
        ["Conteos","17.680.253 incidentes en Bronze/Silver. 2.160 sin cantón asignable. Gold totaliza 17.678.093 incidentes asignables."],
        ["Spine y joins","Dimensión de 224 cantones y calendario continuo. 422.912 claves únicas hasta agosto 2026. Validación de granularidad, sumas y cobertura de joins."],
        ["Geografía","Reasignación documentada de Sevilla Don Bosco mediante su parroquia. Así se reduce un quiebre artificial del histórico de Morona."],
        ["Mes anómalo","Enero de 2024 identificado a posteriori para calidad, excluido como feature. La fuente pública se procesa por lotes."]],
        [116,368]), Spacer(1,12),
      p("Spark construye una OBT de 37 campos. La API y el replay no consumen los campos futuros al calcular entradas. La observación del target se obtiene del conteo efectivamente disponible para la fecha objetivo."),
    ])
    page("Modelado y referencia reproducible",[
      h("Qué cambió por la exploración"),
      p("La prevalencia varió entre 6,74% y 9,34% por cuartil de tamaño. Se comparó contra una regla estacional, se usó una métrica de clase minoritaria y se aprendió P90 por cantón y día usando solo cada pliegue de entrenamiento."),
      p("El promedio de cuatro semanas equivalentes, los rezagos y la relación 7/28 capturan nivel y tendencia. El calendario futuro se conoce al corte. La ablación t+3 pasó de 0,1582 a 0,1784 de PR-AUC media. El aumento queda dentro de la variación entre pliegues."),
      tabla([["Evaluación","Evidencia"],
        ["Validación","Cinco pliegues cronológicos, tres días de purga para t+3 y seis meses reservados."],
        ["Comparación","Dummy y regla de negocio frente a lineal, bosque, boosting, MLP y TimesFM. Los notebooks conservan el ensayo con Ollama."],
        ["Tuning","30 configuraciones por cada uno de tres modelos y por horizonte. HGB t+3 subió de 0,17845 a 0,18524. Desv. 0,05383."],
        ["Champion de PSet 3","HistGradientBoosting v1. Run 8ef2ae5e31c94cdd856e635b91acf08f. PR-AUC de prueba 0,26823."],
        ["Replay de PSet 4",f"HistGradientBoosting v{fixture['version']}. Run {fixture['run_id']}. PR-AUC en holdout local {dec(fixture['pr_auc_holdout_local'],5)}."]],
        [112,372]), Spacer(1,11),
      p(f"La fixture fija de {entero(fixture['tamano'])} filas reproduce PR-AUC {dec(fixture['pr_auc_fixture'],8)} del run del replay. "
        "La prueba usa el artefacto MLflow exportado y una tolerancia absoluta de 1e-6. El identificador del snapshot documenta qué OBT reproduce cada resultado.")
    ])
    page("API, control de acceso y trazabilidad",[
      p("Pydantic verifica tipos, rangos, categorías y coherencia temporal. La fecha de corte queda en la auditoría. Las entradas del estimador se construyen con la firma de PSet 3 y se verifican al cargar el modelo."),
      tabla([["Interacción comprobada","Respuesta observada"],
        ["Solicitud válida",f"Cantón {evid['ejemplo_solicitud']['cod_canton']}, fecha {evid['ejemplo_solicitud']['fecha']}. HTTP 200, "
         f"probabilidad {dec(apa['probabilidad'],5)}, decisión {apa['decision']}, versión {apa['version_modelo']}."],
        ["Solicitud inválida","HTTP 422 al enviar una categoría de región desconocida. Se indica el campo responsable."],
        ["Rastreo","El ID vincula la versión y el run_id con el SHA-256 del snapshot, la OBT y las tablas Gold."],
        ["Respaldo","Regla estacional identificada explícitamente, probabilidad nula y revisión manual si falta cobertura."]],
        [132,352]), Spacer(1,10),
      h("Controles aplicados"),
      p("Contraseñas verificadas con scrypt y sal individual. Cookies HttpOnly y SameSite Strict, sesiones revocables, validación de origen y CSRF, límite de intentos, separación de roles y tokens internos. La API corre como usuario sin privilegios. Los puertos administrativos se atan al equipo local."),
      h("Integración continua"),
      p("CI construye la API y ejecuta pytest ante push o pull request. CD publica el SHA aprobado de main en GHCR. La prueba autónoma utiliza el modelo exportado. La rama juandi publica una imagen de revisión identificada por su SHA."),
      *([imagen(OUT/"evidencia/ci_github.png",435),
         texto("Construcción de imagen y pytest en GitHub Actions, revisión juandi (commit 70a461b).", "small")]
        if (OUT/"evidencia/ci_github.png").is_file() else [])
    ])
    page("Versiones, reentrenamiento y rollback",[
      p("El nuevo modelo reutiliza la preparación y los hiperparámetros del champion. Se ajusta en 730 días anteriores al lote, solo con etiquetas maduras, y calibra el umbral en dos pliegues purgados. La comparación excluye cualquier fecha usada en entrenamiento."),
      p("La propuesta supera el criterio cuando disminuye las omisiones en más de una desviación del diferencial medido en tres ventanas temporales pareadas, alcanza la meta del 10% sobre la regla, conserva margen de PR-AUC de PSet 3 y mejora o mantiene la precisión del modelo de referencia con piso del 20%."),
      tabla([["Medida E02","Champion","Challenger"],["Falsos negativos",r["comparacion_champion"]["fn"],r["comparacion_challenger"]["fn"]],
             ["Falsos positivos",r["comparacion_champion"]["fp"],r["comparacion_challenger"]["fp"]],
             ["Precisión",pct(r["comparacion_champion"]["precision"]),pct(r["comparacion_challenger"]["precision"])],
             ["PR-AUC",dec(r["comparacion_champion"]["pr_auc"]),dec(r["comparacion_challenger"]["pr_auc"])]],[224,130,130]),
      Spacer(1,10),
      p(f"Dos lotes inducidos consecutivos bajaron del piso de precisión. El segundo disparó Kestra por desempeño. "
        f"El run {r['run_id']} quedó {r['estado']} tras la pausa. La brecha de omisiones fue "
        f"{pct(r['regla']['mejora_fn'])}, por debajo del margen {pct(r['regla']['margen_pareado'])}."),
      p(f"El registro local aislado verificó /modelo al pasar de la versión {evid['antes']['version']} a la "
        f"{evid['version_temporal']['version']} y regresar a la {evid['rollback']['version']}, sin construir otra imagen. "
        "La promoción normal exige evidencia y aprobación humana en Kestra.")
    ])
    page("Monitoreo de nueve lotes",[
      imagen(OUT/"deriva_operativa.png",460),
      p("Ocho ventanas de 20 días y una ventana de 18 días. El lote L09 invierte dentro de cada cantón las series de promedio de cuatro semanas, lag de siete días y media de siete días, multiplica esos valores por 1,30 y recalcula la tendencia. Las etiquetas y la regla de comparación se conservan."),
      tabla([["Señal y ventana","Nivel y receptor","Acción"],
        ["PSI > 0,25 de una señal crítica en un lote","Alta / Datos","Revisar distribución y fuente. KS o chi cuadrado respaldan el diagnóstico."],
        ["Precisión < 20%, PR-AUC < 0,13141 o más omisiones que la regla en un lote maduro con 30 positivos o más","Alta / Operaciones","Investigar y revisar subgrupos. Dos lotes con deterioro habilitan reentrenamiento."],
        ["Faltantes o categorías nuevas > 2% en un lote","Alta / Datos","Revisar contrato y cobertura de la fuente."],
        ["p95 > 300 ms o 5xx > 1% en la ventana","Alta / Plataforma","Comprobar errores de servicio y disponibilidad del respaldo."]],
        [200,105,179]), Spacer(1,5),
      texto("PSI de 0,10 a 0,25 orienta revisión. El PSI toma la decisión de deriva; los p-valores con ajuste múltiple respaldan su interpretación.", "small")
    ])
    page("Ética, impacto y criterios de retirada",[
      tabla([["Región","Filas","Positivos","PR-AUC","Avisos","Omisión entre positivos"]]+[
        [g["region"],entero(g["filas"]),entero(g["positivos"]),dec(g["pr_auc"]),pct(g["tasa_alerta"]),
         pct(g["omision_positivos"])] for g in grupos],[100,72,67,61,65,119]),
      Spacer(1,10),
      p("Cada tasa se calcula sobre lotes naturales. Diferencias regionales mezclan cobertura, volumen y prevalencia. No delimitada e Insular tienen menor soporte. Antes de aplicar un umbral por región se requiere revisar suficiencia de eventos y el acceso que resultaría para cada comunidad."),
      p("Un falso positivo ocupa tiempo del supervisor, coordinación y turnos. Un falso negativo afecta a equipos que reciben demanda inesperada y a las personas que pueden esperar más. La alerta requiere contraste humano local, con prioridad para cantones de poca cobertura."),
      tabla([["Condición observable","Respuesta"],
        ["Dos lotes con más omisiones que la regla después de reentrenar","Activar la regla mediante FORZAR_RESPALDO y analizar el histórico."],
        ["5xx > 1% o modelo inaccesible durante 15 min","Pasar a respaldo. Investigar servicio, recuperar alias y confirmar /salud."],
        ["Faltantes o categorías nuevas > 2% en un lote","Contener la carga, corregir contrato y elevar casos sin cobertura para revisión manual."],
        ["Precisión < 20% en dos lotes etiquetados","Ajustar capacidad y umbral con validación temporal antes de reactivar."]],
        [200,284])
    ])
    page("Resultado de negocio por período",[
      imagen(OUT/"negocio.png",490),
      tabla([["Lote","Modelo","Regla","Sin actuar","Cambio vs. regla","Reentrenamiento"]]+[
        [row["lote"],row["desempeno.fn_modelo"],row["desempeno.fn_baseline"],row["desempeno.fn_no_actuar"],
         pct(row["desempeno.reduccion_fn"]),"Rechazado" if row["inducido"] else "—"] for row in lotes],
        [56,63,63,67,107,128]),
      Spacer(1,10),
      p(f"En las ventanas naturales, actuar sobre las alertas habría detectado {entero(perdido)} picos adicionales frente a la regla y generado "
        f"{entero(excess)} falsos positivos adicionales. Son {dec(excess/perdido,1)} falsas alarmas extra por cada pico adicional detectado. "
        "L09 es un ensayo de tolerancia y queda fuera del cálculo principal."),
      h("Igual capacidad por semana"),
      p(f"Con {entero(cupo.alertas_regla)} avisos por método, las omisiones pasaron de {entero(cupo.fn_regla)} a "
        f"{entero(cupo.fn_modelo_cupo)} ({pct(1 - cupo.fn_modelo_cupo / cupo.fn_regla)} menos). "
        "Cada semana se ordena por probabilidad sin consultar etiquetas. El tablero y el anexo semanal documentan el costo y la cobertura.")
    ])
    pagina10 = [
      h("Interpretar la causa antes de modificar el modelo"),
      tabla([["Entradas","Desempeño","Interpretación y respuesta"],
        ["Cambian","Se mantiene","Deriva de datos sin impacto. Confirmar fuente y seguimiento."],
        ["Cambian","Cae","Deriva con impacto. Revisar operación y etiquetas. L09 muestra caída de precisión."],
        ["Estables","Cae","Posible deriva conceptual. Auditar definición, medición y relación entre señales y demanda."]],
        [96,104,284]), Spacer(1,10),
      h("Límites de la evidencia"),
      p("La reconstrucción usó la OBT local y un registro independiente. El archivo tiene distinto hash del snapshot del equipo. Los indicadores son retrospectivos y no miden tiempos de atención ni refuerzo ejecutado. La latencia batch por fila amortiza el costo del bloque. Las tasas HTTP quedan sin valor cuando no hubo tráfico para esa fecha."),
      p("Linux reprodujo la PR-AUC de las dos muestras originales del PSet 3. En la ventana común sobre OBT local, el original y la réplica t+3 evitaron 35 y 34 omisiones a cupo fijo. Queda pendiente repetir el recorrido con Snowflake y el registro remoto autorizados. Antes de un piloto conviene acordar el cupo y verificar cobertura regional."),
      h("Demostración y anexos"),
    ]
    if (OUT/"evidencia/demo_local.mp4").is_file():
        pagina10.append(p('Demostración local en <link href="https://github.com/junilai/pset4/blob/juandi/docs/evidencia/demo_local.mp4" color="#007E68"><u>la rama juandi de GitHub</u></link>. La copia también está en docs/evidencia/demo_local.mp4. La demostración de ingesta cloud requiere la cuenta del equipo.'))
    else:
        pagina10.append(p('Guion de grabación: <link href="demo.md" color="#007E68"><u>docs/demo.md</u></link>. Incluye el orden de demostración hasta siete minutos.'))
    pagina10.append(p("Anexos probatorios en docs/historial y docs/mejoras.md. Incluyen los memos de PSet 1 a 3, el detalle por semana y las pruebas de API, deriva y reentrenamiento."))
    page("Límites, acciones y siguientes pasos", pagina10)
    d = SimpleDocTemplate(str(OUT/f"PSet4_memo_{TEAM}.pdf"),pagesize=A4,leftMargin=52,rightMargin=52,
                          topMargin=45,bottomMargin=56,title="ECU 911 | PSet 4 | Documento técnico")
    d.build(historia,onFirstPage=fter,onLaterPages=fter)

def presentacion(lotes,b,grupos,r):
    path = OUT/f"PSet4_presentacion_{TEAM}.pdf"
    c = canvas.Canvas(str(path),pagesize=(960,540),pageCompression=1)
    c.setTitle("Anticipar picos de demanda | ECU 911")
    cupo = cupo_natural()
    w,h = 960,540
    red = 1-b["fn_modelo"]/b["fn_baseline"]
    extra = b["fp_modelo"]-b["fp_baseline"]
    picos = b["fn_baseline"]-b["fn_modelo"]
    actual = lotes[-1]
    def ink(color): c.setFillColor(colors.HexColor(color))
    def block(t,x,y,width,size=23,color=INK,bold=False):
        part=Paragraph(escape(t),ParagraphStyle("slide",fontName="Helvetica-Bold" if bold else "Helvetica",
                                                 fontSize=size,leading=size*1.19,textColor=colors.HexColor(color)))
        _, alto=part.wrap(width,320)
        if y-alto < 54:
            raise ValueError("Texto fuera de la diapositiva: "+t)
        part.drawOn(c,x,y-alto)
    def base(num,subject,title,subtitle,source):
        ink(WHITE);c.rect(0,0,w,h,fill=1,stroke=0)
        ink(TEAL);c.rect(0,0,10,h,fill=1,stroke=0)
        block(subject.upper(),48,504,840,12,TEAL,True)
        block(title,48,478,866,32,INK,True)
        block(subtitle,48,422,855,18,MUTED)
        c.setStrokeColor(colors.HexColor("#CFDCD7"));c.line(48,50,912,50)
        ink(MUTED);c.setFont("Helvetica",10)
        c.drawString(48,30,source)
        c.drawRightString(912,30,str(num))
    def value(x,y,k,label,width=250):
        block(k,x,y,width,60,TEAL,True)
        block(label,x,y-79,width,20,INK)
    def pair(items):
        for x,(heading,txt) in zip([48,505],items):
            block(heading,x,329,402,25,TEAL,True)
            block(txt,x,280,400,22,INK)
    def fig(path,x,y,a,b):
        c.drawImage(str(path),x,y,width=a,height=b,preserveAspectRatio=True,anchor="c",mask="auto")

    ink(INK);c.rect(0,0,w,h,fill=1,stroke=0)
    c.setStrokeColor(colors.HexColor("#24626A"))
    for radius in (72,112,152,192):
        c.circle(760,254,radius,stroke=1,fill=0)
    ink("#75F0CA");c.circle(760,254,13,stroke=0,fill=1)
    block("PROYECTO FINAL DE CIENCIA DE DATOS",54,470,500,13,"#75F0CA",True)
    block("Anticipar picos de demanda en el ECU 911",54,397,585,52,WHITE,True)
    block("Planificación preventiva por cantón con tres días de anticipación",54,244,540,22,"#C5E3E2")
    block("Tierra, Rodríguez, Rodríguez, Cadena y Jarrín",54,98,590,15,"#C5E3E2")
    c.showPage()

    base(2,"Resultado",f"El modelo habría detectado {entero(picos)} picos adicionales",
         "Comparación retrospectiva en ocho lotes naturales, de marzo a agosto de 2026.",
         "Fuente: ECU 911, simulación del equipo con la OBT local")
    value(48,342,pct(red),"Menos picos omitidos")
    value(346,342,entero(picos),"Picos adicionales que habrían recibido aviso")
    value(644,342,entero(extra),"Falsos positivos adicionales")
    block("La capacidad para revisar avisos determina si la mejora es aprovechable.",48,134,850,23,INK,True)
    c.showPage()

    base(3,"La decisión","El supervisor decide si conviene coordinar refuerzo",
         "A tres días del posible pico, la alerta agrega un insumo a la planificación de turnos.",
         "Fuente: equipo ECU 911, formulación PSet 1")
    pair([("Antes del modelo","La regla habitual compara el promedio de cuatro semanas equivalentes con el umbral histórico local."),
          ("Con apoyo del modelo","El supervisor revisa la alerta, contrasta el contexto y decide si coordina con las instituciones articuladas.")])
    c.showPage()

    base(4,"Cobertura","Hasta 224 cantones por día",
         "La unidad de análisis es el cantón y el día. Cada cantón se compara con su propio historial.",
         "Fuente: equipo ECU 911, modelo dimensional y OBT PSet 2")
    value(48,335,"224","Cantones cubiertos")
    value(360,335,"3 días","Margen de anticipación")
    value(670,335,"1 corte","Diario para un piloto")
    block("El portal público publica meses completos. La operación diaria dependería de una fuente diaria autorizada.",48,127,850,20)
    c.showPage()

    base(5,"Arquitectura","De la fuente de emergencias a la revisión",
         "Cada alerta queda asociada a los datos y a la versión que la generó.",
         "Fuente: equipo ECU 911, arquitectura del proyecto final")
    fig(OUT/"arquitectura.png",46,108,868,276)
    c.showPage()

    base(6,"Comparación","El modelo redujo omisiones en ocho lotes",
         "El lote de estrés aparece aparte. Las barras muestran picos observados que no habrían recibido aviso.",
         "Fuente: ECU 911, simulación local. L09 contiene una alteración intencional.")
    fig(OUT/"negocio.png",66,70,827,309)
    c.showPage()

    base(7,"Capacidad","Una alerta adicional también consume tiempo",
         "Con igual cupo se puede comparar el beneficio sin aumentar el trabajo de revisión.",
         "Fuente: ECU 911, sumas de los ocho lotes naturales")
    value(48,340,entero(cupo.fn_regla - cupo.fn_modelo_cupo),"Picos adicionales anticipados con igual cupo",350)
    block(f"{entero(cupo.alertas_regla)} alertas por método",520,339,379,26,TEAL,True)
    block(f"Sin cupo fijo, el modelo anticipó {entero(picos)} picos adicionales y añadió {entero(extra)} falsas alarmas.",520,290,379,23)
    c.showPage()

    base(8,"Vigilancia","Un cambio de entradas disparó la alerta",
         "La alteración de señales históricas aumentó los avisos de L09.",
         "Fuente: ECU 911, monitoreo del escenario de estrés L09")
    value(48,340,pct(actual["desempeno.precision"]),"Avisos de L09 que correspondían a un pico",360)
    block("Qué hace el equipo",520,340,387,25,TEAL,True)
    block("Revisa los datos, espera el conteo confirmado a tres días y compara la carga con la regla operativa.",520,292,387,23)
    c.showPage()

    base(9,"Control de cambios","El equipo conservó la versión activa",
         "La versión nueva redujo avisos equivocados, pero omitió más días de alta demanda en el mismo lote.",
         "Fuente: ECU 911, lote E02. Reentrenamiento por desempeño verificado en Kestra.")
    value(48,341,entero(r["comparacion_champion"]["fn"]),"Omisiones de la versión activa",345)
    value(514,341,entero(r["comparacion_challenger"]["fn"]),"Omisiones de la versión candidata",345)
    block("La decisión incorpora omisiones, carga de revisión y aprobación humana.",48,136,867,23,INK,True)
    c.showPage()

    base(10,"Equidad y respaldo","La cobertura requiere vigilancia por región",
         "Los subgrupos con pocos eventos necesitan más evidencia antes de ajustar su umbral.",
         "Fuente: ECU 911, métricas regionales de los lotes naturales y política de retirada")
    pair([("Vigilar la atención","Comparar omisiones y carga de alertas junto a la cantidad de observaciones por región. Revisar los efectos con equipos locales."),
          ("Mantener la regla disponible","Si el sistema pierde cobertura o supera los límites acordados, el supervisor activa la regla estacional y revisa la fuente.")])
    c.showPage()

    base(11,"Decisión recomendada","Aprobar un piloto con revisión humana",
         "La reducción de omisiones justifica medir el valor en operación con recursos limitados.",
         "Fuente: equipo ECU 911, resultados retrospectivos de los ocho lotes naturales")
    pair([("Operaciones","Definir cuántos avisos se pueden atender. Medir omisiones, avisos revisados y los refuerzos que realmente se coordinan."),
          ("Datos y plataforma","Validar una fuente diaria autorizada y restaurar el registro del equipo. Escalar después de verificar resultados y carga por región.")])
    c.showPage()
    c.save()


def main():
    lotes, totales, grupos, reentrenamiento = mediciones()
    dibujar(lotes)
    memo(lotes,totales,grupos,reentrenamiento)
    presentacion(lotes,totales,grupos,reentrenamiento)


if __name__ == "__main__":
    main()
