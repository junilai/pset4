# Cambios respecto a los PSets 1–3

Este archivo cumple la sección 10 del enunciado (puntos 4, 5 y 7): registra cada observación recibida en los PSets
1–3, qué se cambió y en qué archivo, y las decisiones de PSets anteriores que se actualizaron en el proyecto final.

## 1. Observaciones del profesor

### PSet 1 · 89/100

| Criterio | Nota | Observación del docente | Corrección y evidencia |
|---|---:|---|---|
| Tres ideas y selección | 15/15 | Bien. | Se conserva la selección de ECU 911. [Memo del PSet 1](historial/PSet1_memo_Tierra_Rodriguez_Rodriguez_Cadena_Jarrin.pdf) |
| Formulación de ciencia de datos | 18/20 | Unidad, target, horizontes, baseline y métricas bien definidos. El 0,70 era arbitrario y la métrica de negocio se acercaba demasiado a recall. | El PSet 3 fijó 0,14057 y 0,15664 con validación temporal y la restricción de precisión de la regla. El PSet 4 reporta omisiones, carga de revisión, comparación a igual presupuesto y un umbral de costo para el piloto. [Umbrales](../src/produccion.py) · [Validación operativa](validacion_operativa.md) |
| Viabilidad técnica y datos | 13/15 | Fuente pública oficial, target reconstruible y grano manejable. Comprobar cobertura exacta por cantón y estabilidad del P90 en bajo volumen. | Se verificaron 224 unidades con 1.888 días por unidad y se comparó el P90 de 2023 y 2025 por estrato. En Q1, 63,0 % de los pares cantón × día de semana cambiaron su corte entero, con una mediana de un incidente. [Cobertura](resultados/cobertura_cantonal.csv) · [Estabilidad](resultados/estabilidad_p90.csv) |
| Viabilidad de negocio | 10/15 | El proceso actual y la capacidad de actuar a t+3/t+7 son supuestos sin validación institucional. | El memo y la presentación distinguen resultados de simulación, línea base de referencia y supuestos. Queda por confirmar con responsables quién recibiría la alerta, qué decisión puede adelantar y con qué datos. [Validación operativa](validacion_operativa.md) |
| Riesgos | 15/15 | Todos tienen verificación y respuesta. | Se conserva la matriz del memo y se documenta el riesgo operativo pendiente. |
| Alcance y MVP | 10/10 | Bien acotado. | Se conserva el MVP de alertas con revisión humana. |
| Pitch | 8/10 | Separar lo validado de lo supuesto. | La presentación del PSet 4 explicita la procedencia de los resultados, la regla de comparación y los requisitos del piloto. [Presentación](PSet4_presentacion_Tierra_Rodriguez_Rodriguez_Cadena_Jarrin.pdf) |

### PSet 2 · Star schema 10/15

El docente validó el grano cantón × día y los ceros del spine. Pidió una dimensión de servicio
o parroquia que ampliara las perspectivas de análisis. Se agregó `dim_servicio` y el hecho
`fct_emergencias_canton_dia_servicio` con grano cantón × día × servicio. Permite analizar
volumen por servicio y región, y se reconcilia contra cada conteo del hecho diario que alimenta
la OBT. [Modelos dbt](../dbt/models/gold/) · [Modelo dimensional](modelo_dimensional.md)

### PSet 3

Pendiente de recibir la retroalimentación del docente.

## 2. Decisiones actualizadas

Decisiones de PSets anteriores que cambiaron (o se precisaron) con la evidencia del PSet 3 y de la producción
simulada. Cada cambio está aplicado en todo el proyecto (código, memo, presentación).

| PSet | Decisión anterior | Decisión actual y motivo | Archivo |
|---|---|---|---|
| 1 | Umbral de decisión: P(y=1) ≥ 0.70 (punto inicial del memo y del pitch) | **0.14057 (t+3) y 0.15664 (t+7)**, elegidos en la CV del PSet 3: mayor recall con precisión al menos igual a la de la regla. Con 0.70 ninguna probabilidad del champion alcanza el umbral (recall 0). | `src/produccion.py` (`UMBRALES`), `api/main.py` (lo devuelve en cada respuesta) |
| 1 | Métrica de negocio: reducir ≥ 10 % los días de alta demanda no anticipados frente a la regla estacional, al menos en t+3 (cifra del pitch) | Se mantiene la métrica, pero la cifra del pitch se reemplaza por el **resultado medido** en 36 lotes (mar–oct 2026): **−14.2 % (t+3) y −8.7 % (t+7)** de días no anticipados frente a la regla, con **1.96× y 1.57× más alertas**; **a igual número de alertas, −1.06 % y −0.97 %**. Siempre se reporta junto al número de alertas y a igual número de alertas, para no inflar el resultado. | `docs/evidencia/historica_36_lotes/evaluacion_resumen.csv`, `notebooks/07_analisis_monitoreo.ipynb` (sección 9), memo §9, presentación |
| 1 | "221 cantones" (pitch) | **224 unidades geográficas**: los 221 cantones, Sevilla Don Bosco (cantón creado en 2025, con su historia reasignada) y las zonas no delimitadas Las Golondrinas y El Piedrero, como se definió en Gold del PSet 2. | `docs/modelo_dimensional.md`, memo, presentación |
| 1 | Señales: incluir población cantonal del INEC | No se integró (no hay tasas por habitante). Las features son relativas al P90 propio del cantón (`ratio_nivel_p90`), lo que resuelve la escala sin población. Queda como siguiente paso. | `src/pipeline.py`, memo §10 |
| 1 | Juicio humano: el responsable operativo revisa cada alerta | Se mantiene, y se agrega un **segundo nivel**: ningún modelo nuevo se promueve sin aprobación humana (pausa en Kestra). Tras la simulación se proponen controles contra la aprobación automática ("rubber-stamping") y un monitoreo central por grupo, porque el responsable local no ve los días no anticipados. | `kestra/reentrenamiento.yml`, memo §6 y §8 |
| 1 | Despliegue: script diario que genera un CSV y un tablero simple | **Batch semanal por lotes** que pasa por una API (FastAPI, Docker) y registra cada predicción en Snowflake; tablero Streamlit. Batch porque la decisión es de turnos/planificación semanal y la fuente se publica por mes. | `api/`, `kestra/produccion_lotes.yml`, `tablero/` |
| 2 | Periodo anómalo declarado: solo 2024-01 | Se agrega **2026-10** (+60 % de volumen diario en la fuente, registros completos y únicos) para que el test `silver_volumen_mensual_estable` no bloquee la carga. Se trata como deriva natural documentada; `es_periodo_anomalo` no es feature. | `dbt/dbt_project.yml` |
| 2 | Fuente: histórico jul-2021 a ago-2026 | Se ingieren **sep y oct 2026** con la misma tubería (flow orquestador nuevo `ingesta.yml`, sin tocar los subflows del PSet 2). Snapshot de producción `data/obt_produccion.parquet` (sha256 `b2094b1f…`). | `kestra/ingesta.yml`, `scripts/snapshot_produccion.py` |
| 2 | Arranque: `docker compose up -d` levantaba todo | Perfiles por fase (`ingesta`, `ml`, `todo`) y `mem_limit` por servicio para la Mac de 8 GB; Spark worker 1536 MB con executor de 1 GB. | `docker-compose.yml`, `.env.example` |
| 3 | Target de producción | Se mantiene `y_h = 1` si `n(t+h)` > P90 del cantón y día de la semana, con el **P90 fijo del período de entrenamiento del champion** (no se recalcula en producción), para comparar champion, challenger y regla contra la misma etiqueta. En octubre ese P90 fijo deja de representar "demanda alta" (prevalencia 0.08 → 0.38): se propone un monitor de prevalencia que pida revisarlo. | `src/produccion.py`, memo §7 y §10 |
| 3 | Referencia del desempeño: media ± desviación de la CV | Se mantiene para la alerta de deriva conceptual y el disparador configurado. Hallazgo: en la simulación histórica el champion rindió por encima de la CV y el disparador quedó inactivo en la simulación histórica. La prueba aislada de entrega verificó que dos lotes maduros consecutivos bajo el umbral vigente lanzan el reentrenamiento. | `monitoreo/config_alertas.yml`, memo §6 |
| 3 | `06_reproduccion.ipynb` | Se movió a `notebooks/pset3/` porque el enunciado reserva `06_simulacion_produccion` y `07_analisis_monitoreo`. | `notebooks/pset3/06_reproduccion.ipynb` |
| 3 | Alias `challenger` = MLP (v2) | Cada reentrenamiento registra su versión como `challenger`; al final de la simulación apunta a v6 (rechazada). La MLP del PSet 3 sigue registrada como v2. | Model Registry (MLflow) |
| 4 | Umbral de latencia p95: 2000 ms | **10,000 ms**: la latencia de punta a punta incluye la escritura síncrona en Snowflake (2.5–6 s por bloque); 2000 ms disparaba en todos los lotes. Fijado tras el lote de prueba y antes de la simulación. | `monitoreo/config_alertas.yml` |
| 4 | Variables de calendario en el PSI | `mes_obj`, `dia_semana`, `dow_obj` y los feriados se calculan pero no alertan: un lote semanal no puede tener la distribución anual del entrenamiento. | `monitoreo/config_alertas.yml` |

## 3. Cifras del pitch del PSet 1 reemplazadas (coherencia, punto 7)

| Cifra del pitch | Reemplazo (sección 9 del memo, `docs/evidencia/historica_36_lotes/evaluacion_resumen.csv`) | Dónde |
|---|---|---|
| Meta "≥ 10 % menos días no anticipados" | Resultado: −14.2 % (t+3) / −8.7 % (t+7) frente a la regla con 1.96× / 1.57× alertas; −1.06 % / −0.97 % a igual número de alertas; el modelo anticipa el 28.7 % / 23.8 % de los días de demanda alta (la regla, el 16.9 % / 16.5 %) | README, memo, presentación y `notebooks/07_analisis_monitoreo.ipynb` |
| Umbral "≥ 0.70" | 0.14057 / 0.15664 | README, memo, presentación |
| "221 cantones" | 224 unidades geográficas | memo, presentación |

## 4. Verificación de la entrega

La rama de entrega parte de la implementación `jarod`, que conserva ambas versiones del PSet 3,
la evidencia histórica de 36 lotes y el escenario de deriva desde L20. La verificación local usa una copia
de la OBT y registra las fixtures de los dos campeones en una instancia de MLflow separada,
con el `run_id` del PSet 3 como referencia. Los identificadores de las corridas de la réplica
corresponden a esa instancia.

| Hallazgo de verificación | Cambio | Archivo |
|---|---|---|
| El paso de promoción aceptaba cualquier aprobación, incluso con una evaluación desfavorable. | Se comprueba la evaluación favorable, la aprobación con motivo y la versión que se comparó. | `kestra/reentrenamiento.yml`, `src/reentrenar.py` |
| El snapshot histórico podía incorporar meses de la simulación si estos ya estaban en la OBT. | Se agregó un corte inclusivo opcional y se documentó el corte de agosto del PSet 3. | `src/datos.py`, `README.md` |
| El CSV de predicciones contenía agregados y el nombre del CSV de reentrenamientos correspondía al registro de decisiones. | Se exportan filas individuales, se conserva el agregado histórico y se distingue el registro de decisiones de las corridas filtradas de MLflow. | `scripts/exportar_evidencia.py`, `docs/` |
| El comando de ejemplo lanzaba las ejecuciones seguidas sin esperar el monitoreo. | El script reproduce los lotes en orden y espera la ejecución hija antes de pasar al siguiente. | `scripts/ejecutar_lotes.py` |
| La descarga de la historia para reentrenar falló al recuperar una respuesta grande desde Snowflake. | Se consulta la historia por trimestres con los mismos límites de fechas y se restaura el orden al tipar. | `src/reentrenar.py` |

La corrida de entrega L12–L23 volvió a ejecutar la selección del PSet 3 y registró 37.632 predicciones únicas. L20 activó las alertas de deriva. Se completaron los dos reentrenamientos de calendario con rechazo. La prueba aislada de desempeño verificó en Kestra el disparo automático, la pausa y el rechazo. [Evidencia de entrega](evidencia/README.md)

## 5. Estructura y continuidad del PSet 3

Se cotejó el árbol del enunciado. Los memos, el pitch y la presentación usan el sufijo
`Tierra_Rodriguez_Rodriguez_Cadena_Jarrin`, con los cinco apellidos en el orden de la portada. Los workflows requeridos están en `proyecto_final/.github/workflows/`,
con copias idénticas en la raíz para que GitHub los ejecute.

Las celdas de `01_eda.ipynb` a `05_seleccion.ipynb` son las del commit `901e96a` de
`FelipeRodriguez04/pset_3`. El notebook de reproducción original está en `notebooks/pset3/`
y resuelve la raíz del proyecto desde su nueva ubicación. Los resultados de negocio
del PSet 4 están en el notebook 07, el memo y la presentación.

## 6. Revisión de portabilidad (rama `santo`)

Se ejecutaron las 207 pruebas en Windows 11 (Python 3.12) y en un contenedor Linux con Python 3.11, igual que en CI.

| Hallazgo | Cambio | Archivo |
|---|---|---|
| En Windows fallaban 4 pruebas porque se leían YAML y JSON con la codificación del sistema (cp1252) y no con UTF-8 (`UnicodeDecodeError` en `config_alertas.yml`). | Toda lectura y escritura de texto declara `encoding="utf-8"`. | `src/experimento.py`, `src/reentrenar.py`, `scripts/probar_disparo_desempeno.py`, `scripts/snapshot_produccion.py`, `tests/test_alertas.py`, `tests/test_api_operacion.py`, `tests/test_modelo.py`, `tests/test_monitoreo_lote.py`, `tests/test_reentrenar.py` |
| La PR-AUC del fixture no se reproducía en Windows: 0.21353 frente a 0.21326 registrados (t+7). Las features coinciden salvo `mes_obj_sin`, que difiere en 1 ulp porque la `libm` es distinta. Meses distintos comparten seno (enero y mayo = 0.5) y el árbol aprendió umbrales que separan esos valores casi iguales. Cambian el 9 % (t+3) y el 18 % (t+7) de las predicciones de la muestra; la PR-AUC se mueve menos de 1e-3. En Linux la reproducción es exacta. | La prueba exacta (1e-6) corre solo en Linux, la plataforma de CI y de la API. Se agregó la misma comprobación para cualquier sistema operativo con tolerancia 2e-3. El modelo no se reentrenó para no invalidar la evidencia de la simulación. | `tests/test_modelo.py`, `README.md` |

**Siguiente paso recomendado:** en el próximo reentrenamiento, redondear la salida de `_seno_coseno`
(`src/pipeline.py`) a 10 decimales. Así meses que comparten seno caen en el mismo valor y el modelo deja de
depender del sistema operativo. Hoy el modelo se sirve siempre desde la imagen Linux, así que en producción no
hay diferencia.
