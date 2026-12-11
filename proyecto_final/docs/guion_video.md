# Guion del video de demostración PSet 4 (entrega en main)

Dec 9, 2026 · @Jarod Tierra

## Qué debe mostrar el video

Es una grabación real de pantalla de 6:54 como objetivo y 7:00 como máximo. Muestra los 7 momentos que pide el enunciado del PSet 4, en este orden: infraestructura, ingesta hasta la OBT, predicción válida e inválida, rollback, alerta por deriva, reentrenamiento con pausa y cambio de modelo, e interruptor de respaldo.

Ejecuta los comandos desde `proyecto_final/`, en el entorno preparado para la demostración. Usa una revisión de `main` que incluya la pestaña Predicciones por día. Anota el commit que realmente uses y distingue en pantalla las ejecuciones grabadas durante la demo de las ejecuciones históricas.

Tres puntos de la entrega cambian la forma de grabar:

- **El challenger no se puede promover si la regla no lo recomienda.** Felipe agregó esa condición en `kestra/reentrenamiento.yml` y `src/reentrenar.py`. Si alguien aprueba un challenger que no mejora, el flujo igual lo rechaza. Por eso el cambio de modelo se muestra así: el reentrenamiento registra una versión nueva con alias `challenger`, y el cambio del modelo que sirve la API se ve en la escena 4, cuando se mueve el alias `champion`. No hay que saltarse la regla para que salga en cámara.
- **Las versiones del champion pueden no ser v1.** La corrida de entrega volvió a registrar los modelos. Antes de grabar hay que anotar la versión actual de cada horizonte (preparación, paso 5).
- **El enlace del video debe ir en el documento técnico.** Al terminar, se reemplaza el enlace al MP4 actual del memo por el del video nuevo.

## Preparación fuera de cámara

Haz todo esto antes de pulsar grabar. Ninguno de estos pasos aparece en el video.

1. **Commit y `.env`.** Desde el repositorio, ejecuta `git fetch origin main` y `git switch --detach origin/main`. Entra a `proyecto_final/` y confirma que `.env` tiene Snowflake, Kestra, MLflow y `ADMIN_TOKEN`. Carga las variables en la terminal: `set -a; source .env; set +a`. No muestres el `.env` en pantalla.
2. **Memoria e imágenes.** Docker Desktop con unos 5 GB. Si no existe la imagen de Kestra, constrúyela: `docker build -t pset4-kestra-python:local kestra/imagen_python`. Construye también las del compose una vez (`docker compose --profile todo build`), para que la escena 1 no se quede esperando.
3. **Prueba completa.** Levanta todo (`docker compose --profile todo up -d`), espera a que `curl -s localhost:8000/salud` responda `"estado":"ok"` y luego apágalo con `docker compose --profile todo stop`. Nunca uses `down -v`: borra el Model Registry.
4. **Ejecuciones para las escenas 2, 5 y 6.** Abre una ingesta exitosa, el lote L20 y el ensayo automático de L20–L21 en el historial de Kestra. Confirma que sus logs estén disponibles. Si el ensayo ya no está en el historial, abre `docs/evidencia/disparo_desempeno.json`. Para cualquier ejecución nueva que escriba datos o mueva alias, usa un esquema y un registro MLflow de demostración.
5. **Versiones del champion.** Con el stack arriba, corre `curl -s localhost:8000/modelo | python -m json.tool` y anota la versión champion de t+3 y de t+7. En MLflow (Models → `ecu911-t3-modelo`) elige una versión distinta que ya exista para el rollback de la escena 4.
6. **Pestañas abiertas en el navegador.** Kestra (http://localhost:8080, con sesión iniciada), MLflow (http://localhost:5001, en Models → `ecu911-t3-modelo`), el tablero (http://localhost:8501) y una consulta de Snowflake preparada para filtrar por el ID de la predicción de la escena 3.
7. **Terminal legible.** Fuente de 18 a 20 puntos, fondo oscuro y el historial limpio (`clear`).
8. **Grabadora.** OBS, QuickTime o la grabadora de Windows, a 1080p, con el micrófono probado. Graba cada escena en un clip aparte: es más fácil repetir una sola y cortar las esperas.

## Plan de tiempos

Los tiempos son del video ya editado. Las esperas largas (ingesta, entrenamiento, procesamiento de un lote) se cortan y se dice en voz alta que se cortaron.

| Escena | Momento del enunciado | Inicio | Duración |
| --- | --- | --- | --- |
| 0 | Apertura | 0:00 | 15 s |
| 1 | Levantar la infraestructura | 0:15 | 30 s |
| 2 | Ingesta hasta la OBT (Kestra, dbt, Spark) | 0:45 | 55 s |
| 3 | Predicción válida, registro y entrada inválida | 1:40 | 50 s |
| 3B | Pronóstico por día y cantón | 2:30 | 24 s |
| 4 | Rollback de versión | 2:54 | 50 s |
| 5 | El lote con deriva dispara una alerta | 3:44 | 55 s |
| 6 | Disparo automático, pausa y decisión sobre el modelo | 4:39 | 95 s |
| 7 | Interruptor de respaldo | 6:14 | 30 s |
| 8 | Cierre | 6:44 | 10 s |

El montaje dura 6:54. Quedan seis segundos de margen antes del máximo de siete minutos.

Graba cada escena por separado y monta los clips en el orden de la tabla.

## Escenas

Cada escena tiene tres partes: lo que se ejecuta, lo que debe verse en pantalla y lo que se dice. La narración está escrita para leerse tal cual. Los corchetes marcan cifras que se leen de la pantalla en el momento.

### Escena 0. Apertura (15 s)

**En pantalla:** el diagrama `docs/arquitectura.png` a pantalla completa.

**Narración:** “Este es nuestro proyecto final de Ciencia de Datos. Anticipamos, con 3 y 7 días, los días de demanda alta de emergencias por cantón del ECU 911. El modelo genera una alerta al responsable del cantón para que la revise. Vamos a mostrar el sistema funcionando de punta a punta.”

### Escena 1. Levantar la infraestructura (30 s)

```bash
docker compose --profile todo up -d
docker compose --profile todo ps
curl -s localhost:8000/salud
```

**En pantalla:** Kestra, Postgres, Spark master y worker, MLflow con su Postgres, la API y el tablero en `running`; `kestra-init` y `dbt` en `Exited (0)`. Después, `/salud` responde con `"estado":"ok"` y los dos modelos cargados. Corta la espera mientras MLflow arranca.

**Narración:** “Levantamos toda la infraestructura con Docker Compose. El endpoint de salud confirma que la API cargó los dos modelos.”

### Escena 2. Ingesta hasta la OBT (55 s)

**Acción:** en Kestra, abre Flows → `ecu911.ingesta` → Execute, con `meses = ["2026-10"]`. Un solo mes basta, y la carga es idempotente: reemplaza el mes en Bronze.

**En pantalla:** el diagrama de Gantt de la ejecución. Primero `ingest_month` (catálogo, descarga, stage y Bronze); después `transform`, con `dbt_build` (Silver, Gold y sus pruebas), `spark_obt` y `reconciliar`. Corta la espera y vuelve cuando todo esté en `SUCCESS`. Abre el log de `reconciliar`.

Si grabas sobre la infraestructura que conserva la corrida de entrega, muestra una ejecución ya terminada en el historial y presenta su fecha y su ID. Si vas a relanzar la ingesta, usa el entorno de demostración.

**Narración:** “Así entra un mes nuevo de datos. Kestra descarga el archivo del portal de datos abiertos y lo carga a Bronze en Snowflake, con reintentos. dbt construye Silver y el esquema estrella de Gold, y corre sus pruebas. Spark arma la OBT a nivel cantón por día. Cortamos la espera. Al final, la reconciliación confirma que la OBT tiene las mismas filas y el mismo total de emergencias que la tabla de hechos.”

### Escena 3. Predicción válida y entrada inválida (50 s)

```bash
curl -s localhost:8000/modelo | python -m json.tool
curl -s -X POST localhost:8000/predecir -H 'Content-Type: application/json' \
  -d @docs/ejemplos/prediccion_valida.json | python -m json.tool
curl -s -w '\nHTTP %{http_code}\n' -X POST localhost:8000/predecir -H 'Content-Type: application/json' \
  -d @docs/ejemplos/prediccion_invalida.json
```

**En pantalla:** `/modelo` muestra `ecu911-t3-modelo`, su versión, el alias `champion` y el `run_id`. La predicción válida devuelve `id_prediccion`, `probabilidad`, `decision`, `accion`, `version_modelo`, `run_id`, `umbral` 0.14057 y `respaldo: false`. La inválida devuelve HTTP 422 y nombra `cod_canton` (cantón 9999) y `dia_semana` (9).

**Comprobación en Snowflake:** copia el ID de la respuesta, pégalo en la consulta preparada y muestra el mismo identificador y la versión en la fila. Usa la tabla del esquema de demostración si es donde está conectada la API.

```sql
SELECT ID_PREDICCION, VERSION_MODELO, RUN_ID
FROM ECU911.PRODUCCION.PREDICCIONES
WHERE ID_PREDICCION = '<ID_DE_LA_RESPUESTA>';
```

**Narración:** “La entrada válida devuelve el ID, la decisión y la versión del modelo. Buscamos ese mismo ID en Snowflake y comprobamos con qué versión se hizo la predicción. Cuando enviamos un cantón o un día de la semana fuera del esquema, la API responde 422 e identifica los campos.”

### Escena 3B. Pronóstico por día y cantón (24 s)

**En pantalla.** Abre el tablero, entra en **Predicciones por día**, elige el horizonte de **3 días** en la barra lateral y selecciona **24/05/2026**. Muestra los **224 cantones**, las **32 alertas** y la tabla ordenada por probabilidad. Activa **Mostrar solo cantones con alerta** para mostrar la lista que revisaría el equipo.

**Narración.** “En el tablero, el equipo elige qué día quiere preparar y con cuánta anticipación. Para el 24 de mayo, el modelo evaluó 224 cantones a tres días y recomendó revisar 32 alertas. Puerto López encabeza la lista, con un 40,5 % de probabilidad de demanda alta.”

### Escena 4. Rollback de versión (50 s)

```bash
.venv/bin/python scripts/demo_operacion.py rollback --h 3 --version <VERSION_ALTERNATIVA>
```

Usa la versión alternativa anotada en la preparación y ejecuta la prueba en el registro MLflow de demostración. Ten a mano la versión original por si se interrumpe el script.

**En pantalla:** el script mueve `champion` a la otra versión y espera a que `/modelo` lo refleje, en unos 30 segundos. Luego lo regresa a la versión original y `/modelo` vuelve a mostrarla. Mientras tanto, refresca la pestaña de MLflow para que se vea el alias moverse. Corta una de las dos esperas.

**Narración:** “Ahora movemos el alias champion a otra versión del registro. No reconstruimos la imagen ni reiniciamos el contenedor: en unos 30 segundos la API toma el cambio y /modelo muestra la versión \[X\]. Para el rollback devolvemos el alias a la versión \[Y\], y la API vuelve a ella de la misma forma.”

### Escena 5. El lote con deriva dispara una alerta (55 s)

**Acción:** abre en Kestra la ejecución histórica de `ecu911.produccion_lotes` para L20. Muestra su ID, la tarea `simular` y el subflujo `monitoreo`. Si necesitas repetirla, usa un esquema de demostración con los insumos y el perfil de entrenamiento preparados. Lanza L20 desde Kestra con los campeones de cada horizonte configurados en MLflow.

**En pantalla:** en el log de `monitoreo`, enfoca el PSI de la distribución de probabilidades y el umbral de severidad alta. En el tablero, marca el contraste entre L19 y L20. Si muestras la corrida histórica, lee los valores registrados de 0,75 y 0,82. Si repites la corrida, lee los valores que salgan.

**Narración:** “A partir de L20 redujimos un 40 % las variables de volumen en 112 unidades geográficas y conservamos el target. En esta ejecución, el PSI de las probabilidades llegó a [valor t+3] y [valor t+7], por encima del umbral alto de 0,25. Antes de L20 hubo avisos medios. En L20 los dos horizontes dispararon la alerta alta.”

### Escena 6. Disparo automático, pausa y decisión sobre el modelo (95 s)

**Acción:** muestra el ensayo controlado del disparador por desempeño en el esquema `ECU911.PRODUCCION_PRUEBA`. Este ensayo es distinto de la alteración de volumen de la escena 5. Aquí se invirtieron las probabilidades de t+3 de dos lotes con etiquetas disponibles para comprobar cuándo entra el reentrenamiento.

**En pantalla, en orden:**

1. Abre el monitoreo del primer lote y el del segundo. Enfoca la primera caída sin disparo y la segunda que lanza el reentrenamiento. Los valores registrados de PR-AUC fueron 0,0435 y 0,0464 frente al mínimo de 0,0776.
2. Abre la ejecución de reentrenamiento, la nueva versión `challenger` en el registro de prueba y la comparación de ambos modelos en el mismo lote etiquetado. Enfoca la mejora de 0,89 puntos porcentuales en la tasa de falsos negativos frente a los 9,37 exigidos.
3. Muestra el estado `PAUSED` en el historial y la decisión registrada de rechazo. Si tienes un clip de la pausa, inserta la tarea `aprobacion` con los campos `aprobar`, `motivo` y `decidido_por`. Si el historial de Kestra ya no está disponible, muestra esos estados y cifras en `docs/evidencia/disparo_desempeno.json` e identifícalo como evidencia guardada.
4. Cierra con `/modelo` para mostrar el champion que sirve la API. El cambio de versión y el retorno ya se demostraron en la escena 4.

**Narración:** “La alerta de deriva de la escena anterior nos pide investigar. El reentrenamiento automático se probó aparte: una caída de desempeño no bastó, pero la segunda consecutiva lanzó el flujo. Entrenamos un candidato y lo comparamos con el champion en un lote etiquetado que ambos tenían reservado para evaluación. El candidato redujo las omisiones en 0,89 puntos porcentuales y la regla exigía 9,37. Kestra se detuvo para revisión humana, quedó registrado el rechazo y el champion siguió activo. El cambio de versión sin reconstruir la imagen se vio en el rollback.”

### Escena 7. Interruptor de respaldo (30 s)

```bash
.venv/bin/python scripts/demo_operacion.py respaldo
```

**En pantalla:** el interruptor encendido (`modo_respaldo: true`), una predicción con `respaldo: true` y `umbral: null`, el interruptor apagado y una predicción con el modelo (`respaldo: false`). El token se lee del `.env` y no se imprime.

**Narración:** “Si el modelo falla o hay que retirarlo, un endpoint protegido con token activa el modo de respaldo. La API deja de usar el modelo y aplica la regla actual: alertar si el promedio de los cuatro mismos días anteriores supera el percentil 90. La respuesta indica que se usó el respaldo. Al apagarlo, vuelve el modelo.”

### Escena 8. Cierre (10 s)

**En pantalla:** el tablero en http://localhost:8501, con los lotes, las alertas y los reentrenamientos marcados.

**Narración:** “A tres días, el modelo habría anticipado 120 picos más que la regla actual, a cambio de 478 avisos adicionales para revisar. Recomendamos un piloto con revisión humana.”

## Comprobaciones después de grabar

1. Confirma en `/modelo` que cada horizonte del registro de demostración volvió a su versión original. Si el rollback se interrumpió, restaura cada alias por separado en MLflow.
2. Confirma en `/salud` que el modo de respaldo volvió a quedar desactivado.
3. Conserva las exportaciones de la corrida de entrega en `docs/*.csv`. Guarda aparte cualquier evidencia nueva de la grabación.
4. Apaga el stack de demostración con `docker compose --profile todo stop`. Evita `down -v` para conservar los volúmenes del registro.

## Edición y entrega del video

- Corta todas las esperas y pon un texto breve como “espera de 3 min recortada”. Así se ve que la ejecución fue real.
- Haz zoom (o sube el tamaño de la fuente) en los JSON y en los logs de Kestra. La versión, el 422, el PSI y el estado `PAUSED` tienen que leerse.
- Revisa que en ningún cuadro aparezcan el `.env`, contraseñas, `ADMIN_TOKEN` o la cuenta de Snowflake.
- Exporta en MP4 de 1080p y comprueba que dure 7 minutos o menos.
- El [montaje de pantalla sin narración](https://github.com/junilai/pset4/releases/tag/demo-pset4) está disponible para añadir las voces. Publica la versión narrada en YouTube como “no listado” o en Google Drive con acceso por enlace.
- **Actualiza el enlace en la entrega.** Sustituye los dos enlaces antiguos del memo (páginas 1 y 10) por la URL nueva. Puedes usar la misma URL en el README y en `docs/guion_video.md`. Abre el enlace sin iniciar sesión para comprobar el acceso del profesor y mantén el MP4 fuera del historial de Git.
