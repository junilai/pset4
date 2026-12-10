"""Política de alertas y clasificación operativa."""
from src.politica import DESV_CV, PR_AUC_CV

NUCLEO = ("prom_4_mismo_dia", "tendencia_7_28", "lag_7d", "media_prev_7d")
PISO = max(0., PR_AUC_CV - DESV_CV)
PSI_CRITICO = .25
MIN_POSITIVOS = 30


def evaluar(lote, deriva, desempeno, sistema, previas, *, cierre_anterior=None, referencia_positivos=None):
    criticas = [x["feature"] for x in deriva if x["psi"] > PSI_CRITICO and x["feature"] in NUCLEO]
    caida = desempeno.get("pr_auc") is not None and desempeno["positivos"] >= MIN_POSITIVOS and (
        desempeno["pr_auc"] < PISO
        or (desempeno["reduccion_fn"] is not None and desempeno["reduccion_fn"] < 0)
        or (desempeno.get("precision") is not None and desempeno["precision"] < .20)
    )
    caida_anterior = bool(previas and previas[-1]["caida"]
                          and (cierre_anterior is None or previas[-1]["hasta"] == cierre_anterior))
    diagnostico = ("deriva_con_impacto" if caida else "deriva_sin_impacto") if criticas else (
        "posible_deriva_conceptual" if caida else "estable"
    )
    alertas = []
    def alerta(tipo, severidad, detalle, accion):
        alertas.append({"id": f"{lote}:{tipo}", "lote": lote, "tipo": tipo, "severidad": severidad,
                        "detalle": detalle, "accion": accion, "destinatario": "Equipo de datos / operaciones"})
    if criticas:
        alerta("deriva", "alta", ", ".join(criticas), "Validar fuente y esperar etiquetas t+3")
    if caida:
        alerta("desempeno", "alta", "PR-AUC bajo el piso, más omisiones que la regla o precisión por debajo de 20%",
               "Revisar etiquetas, cobertura y sesgo por región")
    prevalencia = desempeno.get("prevalencia")
    if (referencia_positivos is not None and prevalencia is not None
            and desempeno["evaluadas"] >= 200 and abs(prevalencia - referencia_positivos) >= .10):
        alerta("tasa_base", "media", f"Picos: {prevalencia:.1%}; histórico: {referencia_positivos:.1%}",
               "Revisar volumen y definición de pico sin cambiar etiquetas automáticamente")
    if (sistema.get("http_p95_ms") or 0) > 300 or (sistema.get("tasa_5xx") or 0) > .01:
        alerta("servicio", "alta", "p95 HTTP > 300 ms o 5xx > 1%", "Comprobar disponibilidad y modo de respaldo")
    if any(x["faltantes_pct"] > .02 or x["nuevas_pct"] > .02 for x in deriva):
        alerta("calidad", "alta", "Faltantes o nuevas categorías > 2%", "Contener lote y revisar contrato")
    return diagnostico, caida, bool(caida and caida_anterior), alertas
