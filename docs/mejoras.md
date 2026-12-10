# Verificación de las mejoras de PSet 4

## Evaluación a igual cupo

| Evaluación | Cantón-día | Alertas del modelo con su umbral | Cupo de la regla | Omisiones de la regla | Omisiones del modelo con cupo igual | Reducción con cupo igual |
|---|---:|---:|---:|---:|---:|---:|
| Ocho lotes naturales t+3, réplica | 35.840 | 2.603 | 1.385 | 2.252 | 2.234 | 0,80 % |
| Ventana común t+3, original | 46.368 | 3.693 | 1.792 | 3.040 | 3.005 | 1,15 % |
| Ventana común t+3, réplica | 46.368 | 3.722 | 1.792 | 3.040 | 3.006 | 1,12 % |
| Ventana común t+7, original | 46.368 | 3.009 | 1.797 | 3.059 | 3.034 | 0,82 % |

En los ocho lotes, el umbral operativo de la réplica evitó 280 omisiones y añadió 938 falsas alarmas. Con 1.385 avisos en cada método, la ventaja bajó a 18 picos. El informe semanal junta las fechas que pertenecen a la misma semana ISO aunque corten un lote. El tablero conserva los límites del lote y muestra el cupo de cada tramo semanal en ese lote. En la evaluación se ordena por probabilidad y se desempata por fecha y cantón, todo antes de consultar la etiqueta. La política de cupo es retrospectiva y requiere un plan de asignación anticipado si se usa en tiempo real.

La comparación ampliada usa observaciones del 1 de marzo al 23 de septiembre de 2026, 224 cantones y 207 días. Los originales t+3 y t+7 reprodujeron PR-AUC de **0,2574702722** y **0,2132561656** en sus respectivas muestras oficiales de 5.000 filas en Linux. En la OBT local, la PR-AUC t+3 fue **0,27625** para el original y **0,27068** para la réplica. Con cupo igualado hay un solo pico de diferencia entre ambos. Los objetivos de t+3 y t+7 se observan en fechas distintas, así que las métricas se interpretan en función del uso de cada horizonte.

El cupo por subgrupo se calcula de forma independiente para revisar cobertura. La suma de esas omisiones puede diferir de la del cupo nacional. Por ejemplo, el original t+3 dejó pasar 40 de los 40 picos insulares al usar el cupo de cinco alertas que emitió la regla en esa región. La regla dejó pasar 39. El subconjunto abarca tres cantones, así que conviene confirmar el resultado con más semanas y vigilar la cobertura antes de asignar recursos con el modelo.

[Cupo por semana](presupuesto_semanal.csv) · [Resultados de la comparación](evidencia/comparacion_campeones.csv) · [Semanas de la ventana común](evidencia/comparacion_campeones_semanas.csv) · [Subgrupos de región y volumen](evidencia/comparacion_campeones_subgrupos.csv)

## Deterioro y aprobación humana

E01 y E02 son dos lotes de 19 días en un registro de demostración. Se invierten tres señales históricas dentro de cada cantón, se multiplican por 1,30 y se ajusta la tendencia. La regla se calcula sobre entradas originales y el conteo real se incorpora después de t+3. Ambos lotes muestran pérdida de precisión. Solo el segundo activa la condición de dos caídas consecutivas y permite comparar al challenger.

Se usa un registro y un almacén operativo aislados. El ensayo local requiere `OPS_DB` y `MLFLOW_TRACKING_URI` de demostración, `OBT_PATH` y `PERFIL_PATH` válidos, y el comando `python -m src.replay estres --reentrenar`. Para Kestra, usa `OPS_SCENARIO=estres` en un proyecto Compose separado y ejecuta `produccion_estres`. El flujo arranca el subflujo de monitoreo al cierre y luego con la información madura. En la pausa, abre la comparación de los dos modelos, evalúa la pérdida de picos y registra la decisión con motivo.

La ejecución de Kestra registró 4.256 predicciones por lote. La precisión fue 9,56 % en E01 y 15,09 % en E02, por debajo del 20 % establecido para el escenario. Kestra lanzó el challenger por `desempeno` y llegó a `PAUSED`. La revisión lo rechazó porque omitió **334 picos** frente a **158** del champion sobre las mismas filas. El flujo terminó en `SUCCESS` y MLflow conservó el alias `champion` en la versión 1. [Estados, alertas y decisión](evidencia/kestra_estres_desempeno.json).

## Pendientes de la cuenta del equipo

Repetir ingesta, transformaciones y exportación de la evidencia operativa con Snowflake y el registro remoto autorizados. Los archivos en este directorio registran una ejecución local sobre la OBT y una comparación reproducible con los artefactos originales. El video local enlazado en el memo cubre el portal y los resultados del ensayo de Kestra. La toma de la ingesta real requiere acceso a la cuenta del equipo.
