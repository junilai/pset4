# Registro de cambios del proyecto final

Cada fila indica qué cambió, por qué y en qué archivo. Hay dos partes: las observaciones recibidas
en la calificación de los PSets 1 a 3, y las decisiones de PSets anteriores que se actualizaron en el
PSet 4.

## 1. Observaciones recibidas en los PSets 1, 2 y 3

> **Pendiente del equipo:** copiar aquí cada observación del profesor (textual) y completar la
> corrección. Las filas de ejemplo muestran el formato.

| PSet | Observación recibida | Qué cambiamos | Archivo(s) |
|---|---|---|---|
| 1 | _(pendiente)_ | | |
| 2 | _(pendiente)_ | | |
| 3 | _(pendiente)_ | | |

## 2. Decisiones actualizadas en el PSet 4

| # | Decisión anterior | Decisión nueva | Motivo | Archivo(s) |
|---|---|---|---|---|
| 1 | **Champion = Chronos-Bolt small** (registro v1, PSet 3) | **Champion = HistGradientBoosting ajustado** (registro v2). Chronos queda en el registro como v1, sin alias y con el tag `estado=retirado_pset4` | En el PSet 3 empataron en el test (PR-AUC 0,3123 vs 0,3118; diferencia no significativa en la CV: +0,011 ± 0,042). HGB tuvo mejor métrica de negocio en el test (−12,5 % de costo frente a −9,7 %), predice unas 180 veces más rápido, se puede reentrenar y explicar por feature, y no necesita PyTorch en la imagen de la API | Registro de MLflow (alias `champion` → v2); `api/`; `docs/PSet4_memo_*.pdf` |
| 2 | Umbral de decisión del champion = 0,265 (Chronos) | **0,145**: el umbral de HGB, elegido en el PSet 3 minimizando 5·FN + FP con sus predicciones fuera de pliegue | Cada modelo tiene su umbral; el de HGB ya estaba registrado como tag `umbral_decision` de la v2 | Tag de la versión 2; `api/modelo.py` lo lee del registro |
| 3 | PSet 1: umbral inicial de 0,70 de probabilidad | Se mantiene el 0,145 del PSet 3 | El umbral del PSet 1 era un valor inicial sin modelo; el del PSet 3 sale del costo FN:FP = 5:1 | `docs/historial/` (PSet 1) vs `src/operacion.py` |
| 4 | PSet 1: horizontes t+3 y t+7 | Solo **t+3** (ya decidido en el PSet 3) | El modelo de producción es uno solo; t+7 queda como siguiente paso | `src/datos.py` (`HORIZONTE = 3`) |
| 5 | Target: P90 por (cantón, día de la semana) aprendido en el entrenamiento | Igual, pero **fijo en producción**: la tabla `ML.UMBRALES_P90` se calcula una vez con el entrenamiento original y no cambia al reentrenar | Para que champion y challenger se comparen contra el mismo target y las cifras de negocio sean comparables entre lotes | `src/simulacion.py`, `src/reentrenar.py` |
| 6 | Snowflake: esquemas BRONZE/SILVER/GOLD/OBT | Se agrega el esquema **ML** (LOTES_SIMULACION, UMBRALES_P90, PREDICCIONES, SOLICITUDES, MONITOREO, ALERTAS) | Operación del modelo separada de los datos analíticos | `kestra/pset2/snowflake_setup.yml`, `src/snowflake_io.py` |
| 7 | Kestra: `kestra/flows/*.yml`, flujo principal `run_all`, red Docker `pset2` | `kestra/ingesta.yml` (id `ingesta`, antes `run_all`), subflujos en `kestra/pset2/`, red `ecu911` | Estructura del repositorio pedida en el PSet 4 y un solo docker-compose | `kestra/`, `docker-compose.yml` |
| 8 | MLflow en `Pset_3/docker-compose.yml` (volúmenes `pset3_*`) | Un solo `docker-compose.yml` con Kestra, Spark, MLflow, API y tablero. Los volúmenes de MLflow se copiaron a `ecu911_mlflow-db` y `ecu911_mlflow-artifacts` (101 corridas y el registro del PSet 3) | Levantar todo con un solo comando | `docker-compose.yml` |
| 9 | Métrica de negocio del PSet 3: reducción de FN frente a la regla con el mismo número de alertas | Se mantiene para la **regla de promoción** (tiene desviación de la CV: 0,035) y se agrega el **costo 5·FN + FP con el umbral de operación** para el monitoreo por lote: ahorro frente a la regla y frente a no actuar | El costo con el umbral real es lo que vive la operación; la reducción de FN a igual número de alertas compara rankings | `src/operacion.py`, `monitoreo/alertas.py` |

## 3. Decisiones nuevas del PSet 4 (resumen; detalle en el memo)

- **Patrón batch:** la reunión de planificación necesita la predicción de t+3 una vez al día para los
  224 cantones; ver memo, sección 5.
- **Lotes:** 12 lotes mensuales del año de prueba (fechas objetivo 2025-09 a 2026-08). El desempeño
  del lote k se calcula en el paso k+1, cuando llega su target.
- **Deriva inducida:** lote 10 (2026-06), todas las features de conteo × 0,5 (falla simulada de la
  fuente). El target no se altera.
- **Umbrales de alerta:** PSI 0,10 / 0,25 (verificado: los lotes sin alterar no pasan de 0,02 en las
  features de conteo); PR-AUC < media CV − 2 sd (0,093); ahorro frente a no actuar < media CV − 1 sd
  (0,5 %); tasa de alertas fuera de [1 %, 30 %].
- **PSI sin el bin de faltantes:** `media_anio_previo` falta en todo el primer año del histórico,
  así que el PSI con faltantes daba 1,85 en todos los lotes (falsa alarma estructural). Los
  faltantes se vigilan aparte (alerta si suben más de 5 puntos sobre la referencia).
- **Ventana de reentrenamiento:** histórico completo más los lotes con target, con peso 3. En la
  exploración, pesos de 20 a 100 o una ventana móvil de 3 meses empeoraron al challenger.
- **Pruebas de comportamiento:** las tolerancias se midieron con el champion sobre 3.000 cantón-días.
  Con un 50 % más de emergencias recientes, el 98,8 % de las filas no baja su probabilidad. Con la
  historia al 30 % de su P90 alerta el 0,3 %, y al 200 % de su P90 alerta el 97 %.

## 4. Incidentes de la operación

| Fecha | Qué pasó | Impacto | Corrección |
|---|---|---|---|
| 2026-12-10 | En el paso 7, el disparo por calendario lanzó `ecu911.reentrenamiento`. El challenger se entrenó y se registró como v3, pero la tarea `resumen` falló porque el filtro Pebble `number` solo acepta texto y recibió un Double. La ejecución terminó antes de la pausa de aprobación, y con ella fallaron `monitoreo` (paso 7) y `produccion_lotes`. | No hubo decisión de promoción. El champion v2 siguió atendiendo sin interrupción. | Se quitó el filtro del mensaje y se volvió a desplegar el flujo. La v3 se conservó en el registro con `estado = descartado_fallo_orquestacion`, sin alias, y su corrida se marcó como borrada en MLflow. La simulación se relanzó desde el lote 7. Puntuar y monitorear son idempotentes: borran las filas del lote o del paso antes de escribir. |
| 2026-12-10 | Repetición del paso 7: el challenger v4 obtuvo exactamente las mismas métricas que la v3, lo que confirma que el entrenamiento es reproducible. La regla recomendó no promover y la decisión de la pausa fue rechazar. La tarea `decidir` registró el rechazo en la versión, pero falló al etiquetar la corrida (`MlflowClient.set_tags` no existe). | El champion v2 no cambió. La corrida de la v4 quedó sin las etiquetas de la decisión, y el alias `challenger` siguió apuntando a la versión rechazada. | `decidir` ahora etiqueta la corrida con `set_tag` y quita el alias `challenger` tanto al aprobar como al rechazar. Se reconstruyó la imagen, se cerró la decisión de la v4 con el código corregido y la simulación siguió desde el lote 8 (el paso 7 de monitoreo ya estaba guardado). Las reanudaciones de la pausa se hacen con un cliente HTTP en UTF-8, porque curl en Git Bash corrompía las tildes del motivo. |
