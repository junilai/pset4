# Guion del video de demostración (≤ 7 min)

El video muestra los 7 momentos que pide el enunciado. Se graba **una sola vez**, en la máquina del dueño de la rama
elegida, con el stack ya construido. Los tiempos son de **video editado**: las esperas largas (ingesta, entrenamiento)
se cortan o se aceleran, y se dice en voz que se cortó.

**Orden de grabación:** el momento 6 deja residuo en MLflow y en el tablero (ver "Limpieza después del momento 6").
Por eso la toma del **Cierre** (tablero completo con los 36 lotes y solo reentrenamientos rechazados) se graba
**antes** del momento 6 y se monta al final en edición; el momento 6 se graba al último y se limpia a continuación.

Todos los comandos se ejecutan desde `proyecto_final/`, con el `.env` completo y estas variables cargadas en la
terminal (no se muestran en pantalla):

```bash
set -a; source .env; set +a
```

## Antes de grabar (fuera de cámara)

1. Docker Desktop con ~5 GB de memoria; cerrar apps pesadas.
2. Imágenes listas: `docker build -t pset4-kestra-python:local kestra/imagen_python` (si no existe) y las del compose.
3. Dejar el sistema en el **estado de demo** (ver la sección final):
   `docker compose --profile todo up -d` → esperar a que la API diga `ok` → `.venv/bin/python scripts/estado_demo.py`
   → `docker compose --profile todo stop` (así el momento 1 arranca desde cero).
4. Pestañas abiertas: Kestra (http://localhost:8080, sesión iniciada), MLflow (http://localhost:5001 → Models →
   `ecu911-t3-modelo`), tablero (http://localhost:8501), una terminal con letra grande.

## Momentos

| # | Momento | Tiempo | Duración |
|---|---|---|---|
| 1 | Levantar la infraestructura | 0:00–0:40 | 40 s |
| 2 | Ingesta hasta la OBT (Kestra, dbt, Spark) | 0:40–1:45 | 65 s |
| 3 | Predicción válida e inválida | 1:45–2:30 | 45 s |
| 4 | Rollback de versión | 2:30–3:25 | 55 s |
| 5 | El lote con deriva dispara una alerta | 3:25–4:30 | 65 s |
| 6 | Reentrenamiento, pausa de aprobación y cambio de modelo | 4:30–6:10 | 100 s |
| 7 | Interruptor de respaldo | 6:10–6:50 | 40 s |
| | Cierre | 6:50–7:00 | 10 s |

### 1. Levantar la infraestructura (40 s)

```bash
docker compose --profile todo up -d
docker compose --profile todo ps
curl -s localhost:8000/salud
```

**Qué se ve:** los contenedores de Kestra, Postgres, Spark master/worker, MLflow (+ Postgres), API y tablero en
`running`/`healthy`, y `kestra-init` y `dbt` en `Exited (0)`. `/salud` responde
`{"estado":"ok","modelos":{"3":true,"7":true},"modo_respaldo":false}`.
**Decir:** un solo `docker-compose.yml` con perfiles; el proyecto se llama `pset2` para conservar el Model Registry.
Cortar la espera hasta que MLflow esté `healthy` (~30–60 s).

### 2. Ingesta hasta la OBT: Kestra, dbt y Spark (65 s)

Kestra → Flows → `ecu911.ingesta` → **Execute** con `meses = ["2026-10"]` (un mes basta; es idempotente: el
`COPY INTO` reemplaza la partición del mes).

**Qué se ve:** el Gantt de la ejecución: `ingest_month` (catálogo CKAN → descarga → stage → Bronze), luego
`transform` con `dbt_build` (Silver/Gold + tests), `spark_obt` (OBT) y `reconciliar`. Abrir el log de
`reconciliar` (filas OBT = hecho, emergencias conservadas). **Cortar** mientras corre (varios minutos) y volver al
final en `SUCCESS`.
**Alternativa si no hay tiempo de correrla:** mostrar la ejecución ya hecha de la ingesta de sep–oct
(`ecu911.ingesta`, historial de ejecuciones) y su `transform` en `SUCCESS`.
**Nota de memoria:** al terminar, `docker compose --profile todo stop spark-master spark-worker` libera ~1.5 GB para
el reentrenamiento.

### 3. Predicción válida y entrada inválida rechazada (45 s)

```bash
curl -s localhost:8000/modelo | python -m json.tool
curl -s -X POST localhost:8000/predecir -H 'Content-Type: application/json' \
  -d @docs/ejemplos/prediccion_valida.json | python -m json.tool
curl -s -w '\nHTTP %{http_code}\n' -X POST localhost:8000/predecir -H 'Content-Type: application/json' \
  -d @docs/ejemplos/prediccion_invalida.json
```

**Qué se ve:** `/modelo` con `ecu911-t3-modelo` v1 `champion` y su `run_id`; la predicción válida con
`id_prediccion`, `probabilidad`, `decision`, `accion` (texto del PSet 1), `version_modelo`, `run_id`, `umbral` 0.14057
y `respaldo: false`; la inválida con **HTTP 422** que nombra `cod_canton` (cantón `9999` desconocido) y
`dia_semana` (9 > 7).
**Limpieza después de grabar:** la predicción válida queda en `PREDICCIONES` con `lote_id = DEMO_VIDEO`:
`DELETE FROM ECU911.PRODUCCION.PREDICCIONES WHERE LOTE_ID = 'DEMO_VIDEO';` en Snowflake.

### 4. Rollback de versión (55 s)

```bash
.venv/bin/python scripts/demo_operacion.py rollback --h 3 --version 6
```

**Qué se ve:** el script mueve el alias `champion` de `ecu911-t3-modelo` a v6 (un challenger ya rechazado) y espera
a que `/modelo` lo refleje (~30 s, caché de la API, **sin reiniciar ni reconstruir**); luego lo regresa a v1 y
`/modelo` vuelve a v1 (~30 s). En paralelo, refrescar MLflow → Models para ver el alias moverse. **Cortar** una de
las dos esperas de 30 s.
**Decir:** es una demostración manual, no una promoción; las respuestas quedan en `docs/evidencia/rollback_t3_*.json`.

### 5. El lote con deriva dispara una alerta (65 s)

```bash
.venv/bin/python scripts/estado_demo.py --relanzar L20 --limpiar
```

**Qué se ve:** el script borra antes las predicciones de L20 (para no duplicarlas) y crea una ejecución de
`ecu911.produccion_lotes` con `lote_id = L20`; seguir el enlace que imprime. En Kestra: `simular` (envía 1,568 filas
por horizonte a la API) y el subflow `monitoreo`. En el log de `monitoreo`, las líneas **ERROR** (severidad alta) de
`psi_probabilidad` (~0.75 en t+3, ~0.82 en t+7, umbral 0.25) y las **WARN** (media) de PSI en
`n_gestion_sanitaria`. Luego el tablero (http://localhost:8501): lote L20 marcado con alerta, el salto del PSI de
la probabilidad y la caída de la tasa de alertas. **Cortar** la ejecución (~2.5–3 min).
**Decir:** desde L20 se multiplicó por 0.6 el volumen reportado de 112 de 224 cantones (cambio del sistema de
reporte), sin tocar el target; los lotes normales L02–L15 no dispararon esta alerta.
**Alternativa sin relanzar:** abrir en Kestra la ejecución original de `monitoreo` para L20 y el tablero.

### 6. Reentrenamiento con pausa de aprobación y cambio de modelo (100 s)

Kestra → Flows → `ecu911.reentrenamiento` → **Execute** con `h = 3`, `motivo = manual: demostración del video`
(o `curl -u "$KESTRA_ADMIN_USER:$KESTRA_ADMIN_PASSWORD" -X POST -F h=3 -F "motivo=manual: demostración del video" http://localhost:8080/api/v1/main/executions/ecu911/reentrenamiento`).

**Qué se ve:**
1. `reentrenar_evaluar` (entrena con la ventana: train del PSet 3 + lotes con target, más peso a los recientes;
   registra la corrida con `fase = reentrenamiento` y la versión nueva con alias `challenger`). **Cortar** el
   entrenamiento (algunos minutos).
2. El log de `recomendacion`: tasa de FN y PR-AUC del champion y del challenger en el mismo lote que ninguno vio, y
   la recomendación de la regla de promoción.
3. La ejecución en **PAUSED** en `aprobacion`. Clic en **Resume**: `aprobar = true`, `motivo = demostración del cambio de modelo`,
   `decidido_por = responsable del modelo`.
4. `promover` mueve `champion` a la versión nueva. En la terminal, sin reiniciar nada:
   `sleep 35; curl -s localhost:8000/modelo | python -m json.tool` → t+3 con la versión nueva.
5. Volver al original: `.venv/bin/python scripts/estado_demo.py` (champion v1 en ambos horizontes).

**Decir:** en la simulación los 8 reentrenamientos (4 eventos × 2 horizontes) se **rechazaron**; aquí se aprueba solo
para mostrar el cambio de modelo, y se revierte al instante. El modelo no se promueve solo: el código sí se despliega
automáticamente (CD), el modelo necesita una persona.

### 7. Interruptor de respaldo (40 s)

```bash
.venv/bin/python scripts/demo_operacion.py respaldo
```

**Qué se ve:** encendido → `{"modo_respaldo": true}` → predicción con `respaldo: true` (decide la regla de negocio:
promedio de las 4 ocurrencias previas del mismo día > P90, sin modelo, `umbral: null`) → apagado → predicción con el
modelo (`respaldo: false`, v1). El token se lee de `.env` y no se imprime; el script borra sus filas de prueba.

### Cierre (10 s) — grabar ANTES del momento 6

Mostrar el tablero completo (36 lotes) y decir el resultado: frente a la regla, el modelo evita 14 % (t+3) de los
días no anticipados con el doble de alertas; a igual número de alertas, ~1 %.

## Volver al estado de demo entre tomas (`scripts/estado_demo.py`)

```bash
.venv/bin/python scripts/estado_demo.py                          # champion = v1 (t+3 y t+7) y respaldo apagado
.venv/bin/python scripts/estado_demo.py --relanzar L20 --limpiar # además relanza el lote con deriva
```

- Restaura el alias `champion` a v1 en ambos modelos y espera a que `/modelo` lo muestre; apaga el interruptor de
  respaldo. El alias `challenger` no se toca.
- `--relanzar L20 --limpiar` borra las predicciones de L20 en `PREDICCIONES` y sus líneas en el log de sistema antes de
  relanzar (sin `--limpiar` las duplica). `LOTES_ENVIOS`, `EVALUACION`, `MONITOREO` y `ALERTAS` se reemplazan por lote.
- Qué queda después de grabar y cómo limpiarlo:
  - Momento 3: una fila `DEMO_VIDEO` en `PREDICCIONES` (borrarla con el `DELETE` de arriba).
  - Momento 6: una corrida y una versión nuevas en MLflow (v7 o siguiente) y filas `pendiente` y `promovido`
    en `REENTRENAMIENTOS` con motivo `manual: demostración del video`. Las filas no se borran (es auditoría); la
    evidencia entregada en `docs/*.csv` se exportó antes y **no** se debe volver a exportar después de grabar, salvo
    que se quiera incluir la demo y documentarla. Etiquetas y alias de MLflow: ver la limpieza de arriba.
  - Si se repite el momento 6, la versión nueva vuelve a cambiar; `estado_demo.py` siempre devuelve champion a v1.
### Limpieza después del momento 6 (obligatoria)

La aprobación en vivo deja: (a) `champion` en la versión nueva (lo revierte `estado_demo.py`), (b) la versión nueva
(v7 o siguiente) con las etiquetas `decision=promovido` y `champion_previo`, (c) el alias `challenger` movido a esa
versión y (d) un reentrenamiento `promovido` extra en el tablero en vivo. Pasos, en este orden:

```bash
.venv/bin/python scripts/estado_demo.py     # champion = v1 en t+3 y t+7
.venv/bin/python - <<'PY'
from dotenv import load_dotenv; load_dotenv(".env")
from mlflow import MlflowClient
from src.experimento import configurar_mlflow
configurar_mlflow(); c = MlflowClient()
NUEVA, ULTIMA_RECHAZADA = "7", "6"          # ajustar: versión creada por la demo y la última challenger rechazada
for h in (3,):                               # el momento 6 usa h = 3
    n = f"ecu911-t{h}-modelo"
    c.set_model_version_tag(n, NUEVA, "decision", "demo_revertida")
    c.set_registered_model_alias(n, "challenger", ULTIMA_RECHAZADA)
    print(n, c.get_registered_model(n).aliases)
PY
```

Verificar en MLflow → Models que `champion` = v1, `challenger` = última rechazada y la versión de la demo con
`decision = demo_revertida`.

Las filas extra de `REENTRENAMIENTOS` (`pendiente` y `promovido`, motivo `manual: demostración del video`) **permanecen
en Snowflake** como auditoría y por eso el tablero en vivo mostrará un reentrenamiento `promovido` más; **no** están en
los CSV exportados (`docs/*.csv`), que se generaron antes de grabar. Por eso el Cierre se graba antes del momento 6.

- Si Kestra muestra una ejecución de `reentrenamiento` en pausa de una toma anterior, decidirla (Resume con
  `aprobar = false`) antes de lanzar otra: el flow corre uno a la vez y la pausa retiene el turno.
