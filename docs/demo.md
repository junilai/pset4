# Guion de demostración, máximo 7 minutos

| Tiempo | Evidencia que se muestra | Paso |
|---|---|---|
| 0:00–0:50 | Servicios y accesos del proyecto | Ejecutar `docker compose up -d` y `docker compose ps`. Mostrar API y Kestra sin mostrar secretos. |
| 0:50–1:55 | Ingesta hasta la OBT | En Kestra, abrir una ejecución autorizada de `ingesta` de un mes. Enseñar la ejecución de dbt, las métricas de calidad y el resultado de Spark. Ocultar identificadores de cuenta Snowflake si se ven. |
| 1:55–2:45 | Predicción HTTP 200, rechazo HTTP 422 | Iniciar sesión con operador, cargar ejemplo y mostrar identificación, versión y fecha objetivo. Enviar región incorrecta con el cliente de prueba y mostrar el campo reportado. |
| 2:45–3:30 | Cambio de versión y rollback | En el registro de replay, usar `python -m scripts.verify_local` y mostrar `docs/evidencia/api_rollback.json`. Si se hace en UI, restaurar de inmediato el alias inicial. |
| 3:30–4:30 | L09, alerta y datos de operación | Mostrar el lote alterado y comparación con lotes naturales. Explicar que los conteos observados se concilian al final de t+3. |
| 4:30–5:50 | Challenger y aprobación explícita | Mostrar en Kestra el paso pausado, aplicar la decisión que resulte de la comparación y verificar la versión activa. Para el replay con la evidencia entregada, la decisión es rechazar. |
| 5:50–6:40 | Respaldo y cierre | Activar `FORZAR_RESPALDO=1`, consultar y comprobar respuesta con regla estacional. Reponer el modo normal antes de finalizar. |

La demo local usa una OBT ya disponible. Una captura de ingesta o carga en Snowflake debe provenir de una ejecución auténtica con la cuenta del equipo. El guion permite recortar el tiempo de espera a AWS, Snowflake o Docker sin presentar una ejecución anterior como una nueva.
