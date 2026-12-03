# Demostración del proyecto final

[Ver el video](evidencia/demo_pset4.mp4). La grabación usa capturas y respuestas de la ejecución local con narración. Los tiempos de espera se omitieron en la edición.

| Tramo | Evidencia |
|---|---|
| Infraestructura | `docker compose --profile todo up -d --build` y estado de los contenedores. |
| Datos | Ingesta de octubre en Kestra, pruebas de dbt, materialización de Spark y conteo de llaves en Snowflake. [Ejecución](evidencia/ingesta_local.json) |
| API | Respuestas 200 y 422 en `POST /predecir`. [Respuestas](evidencia/api_local.json) |
| Rollback | `GET /modelo` mostró v1 → v2 → v1 en el registro aislado. Se conservó la imagen y el contenedor. [Respuestas](evidencia/rollback_local.json) |
| Deriva | L20 activó alertas altas en los dos horizontes. [Log de Kestra](evidencia/deriva_local.json) |
| Reentrenamiento | Al madurar los lotes alterados se solicitó una verificación manual. La comparación en L21 mejoró 1,79 puntos la tasa de omisiones, frente a los 9,37 puntos del umbral. Kestra registró la pausa y el rechazo, con v1 activa al cerrar. [Estados de la ejecución](evidencia/reentrenamiento_local.json) |
| Respaldo | Activación del interruptor, respuesta de la regla estacional y restauración del modo normal. [Respuestas](evidencia/api_local.json) |
| Corrida de entrega | L12–L23 y comparación del modelo con la regla estacional para ambos horizontes. [Resultados](evaluacion_resumen.csv) |
| Calendario | Dos flujos de Kestra compararon por horizonte el candidato y el vigente, pasaron por la pausa y registraron el rechazo. [Estados y métricas](evidencia/reentrenamiento_calendario_L19.json) |
| Desempeño | Una prueba aislada provocó dos caídas consecutivas y activó el flujo. Se registraron el candidato, la comparación, la pausa y el rechazo. [Ejecución](evidencia/disparo_desempeno.json) |

En la simulación histórica los reentrenamientos se dispararon por calendario. El análisis posterior del notebook 07 muestra por qué la referencia de validación cruzada no detectó el deterioro del grupo alterado con el disparador global.
