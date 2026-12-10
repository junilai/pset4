"""
Alertas (sección 6.3). Cada alerta sigue la plantilla: métrica, umbral, ventana, severidad,
quién la recibe y acción. Solo las de DESEMPEÑO disparan reentrenamiento (sección 7.1):
la deriva de datos sin caída de desempeño no reentrena.

Umbrales (justificación en docs/cambios.md y en el memo):
- PSI 0,10 / 0,25: convención de la industria. Verificado con los 11 lotes sin alterar:
  PSI máximo de una feature de conteo = 0,02 (margen amplio).
- PR-AUC: media de la CV del PSet 3 menos 2 desviaciones (0,174 - 2*0,040 = 0,093).
- Ahorro de costo frente a no actuar: media de la CV menos 1 desviación (0,060 - 0,055 = 0,005):
  por debajo, el modelo ya no ahorra nada frente a no anticipar.
- Tasa de alertas: fuera de [1%, 30%]. La CV da 4,6% pero en el año de prueba va de 6% a 18%
  según la estacionalidad; una banda estrecha daría falsas alarmas. < 1% = el modelo "se apagó".
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Alerta:
    id: str
    metrica: str
    descripcion_umbral: str
    ventana: str
    severidad: str
    destinatario: str
    accion: str
    dispara_reentrenamiento: bool = False


DATOS = "Equipo de datos (ingesta / OBT)"
DS = "Ciencia de datos"
OPS = "Jefatura de operaciones ECU 911"
PLAT = "Plataforma (API)"

ALERTAS = {
    "psi_alto": Alerta("psi_alto", "PSI de una feature de conteo", "> 0,25", "1 lote", "Alta", DATOS,
                       "Revisar la fuente (ingesta, dbt, Spark) antes de usar las predicciones del lote; "
                       "no reentrenar con datos alterados"),
    "psi_moderado": Alerta("psi_moderado", "PSI de una feature de conteo", "0,10 - 0,25", "2 lotes seguidos",
                           "Media", DATOS, "Revisar si es un cambio real de la demanda o de la fuente"),
    "faltantes": Alerta("faltantes", "% de faltantes de una feature", "> referencia + 5 pp", "1 lote", "Alta",
                        DATOS, "Revisar la ingesta y los lags de la OBT"),
    "fuera_rango": Alerta("fuera_rango", "% de valores fuera de rango", "> 1%", "1 lote", "Media", DATOS,
                          "Revisar valores negativos o extremos en la fuente"),
    "categoria_nueva": Alerta("categoria_nueva", "Categorías no vistas (cantón / región)", "> 0", "1 lote",
                              "Alta", DATOS, "Actualizar el catálogo de cantones y reentrenar; la API las rechaza (422)"),
    "tasa_alerta": Alerta("tasa_alerta", "Tasa de alertas del modelo", "< 1% o > 30%", "1 lote", "Alta",
                          f"{DS} + {OPS}", "Revisar fuente y modelo antes de la reunión de planificación; "
                          "si se confirma una falla, activar el interruptor de respaldo"),
    "pr_auc_bajo": Alerta("pr_auc_bajo", "PR-AUC del lote (target llegado)", "< 0,093 (media CV - 2 sd)", "1 lote",
                          "Alta", DS, "Disparar reentrenamiento y comparar challenger vs champion",
                          dispara_reentrenamiento=True),
    "sin_ahorro": Alerta("sin_ahorro", "Ahorro de costo frente a no actuar", "< 0,5% (media CV - 1 sd)", "1 lote",
                         "Alta", f"{DS} + {OPS}", "Disparar reentrenamiento; si persiste 2 lotes después de "
                         "reentrenar, pasar a modo respaldo", dispara_reentrenamiento=True),
    "respaldo_en_uso": Alerta("respaldo_en_uso", "% de predicciones con respaldo", "> 0%", "1 lote", "Alta",
                              f"{PLAT} + {DS}", "Revisar por qué no cargó el modelo (MLflow, alias, artefacto)"),
    "errores_5xx": Alerta("errores_5xx", "Tasa de errores 5xx", "> 1%", "1 lote", "Alta", PLAT,
                          "Revisar logs del contenedor de la API"),
    "errores_4xx": Alerta("errores_4xx", "Tasa de errores 4xx", "> 5%", "1 lote", "Media", f"{PLAT} + {DATOS}",
                          "Revisar el formato de las entradas que envía el flujo batch"),
    "latencia_p95": Alerta("latencia_p95", "Latencia p95 por solicitud de 224 cantones", "> 2000 ms", "1 lote",
                           "Media", PLAT, "Revisar recursos del contenedor"),
}

UMBRALES = {
    "psi_alto": 0.25, "psi_moderado": 0.10, "faltantes_pp": 0.05, "fuera_rango": 0.01,
    "tasa_alerta_min": 0.01, "tasa_alerta_max": 0.30, "errores_5xx": 0.01, "errores_4xx": 0.05,
    "latencia_p95_ms": 2000.0,
}


def umbrales_desempeno(ref: dict) -> dict:
    m, s = ref["cv"]["media"], ref["cv"]["std"]
    return {"pr_auc": m["pr_auc"] - 2 * s["pr_auc"],
            "ahorro_vs_nada": m["ahorro_vs_nada"] - 1 * s["ahorro_vs_nada"]}


def tabla_markdown() -> str:
    filas = ["| Métrica | Umbral | Ventana | Severidad | Quién la recibe | Acción | ¿Reentrena? |",
             "|---|---|---|---|---|---|---|"]
    for a in ALERTAS.values():
        filas.append(f"| {a.metrica} | {a.descripcion_umbral} | {a.ventana} | {a.severidad} | {a.destinatario} "
                     f"| {a.accion} | {'Sí' if a.dispara_reentrenamiento else 'No'} |")
    return "\n".join(filas)
