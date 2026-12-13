# Proyecto final ECU 911 — alerta de demanda alta de emergencias por cantón (PSets 1–4)

Anticipamos los **días de demanda inusualmente alta de emergencias por cantón** a **t+3** (ciclo de turnos) y
**t+7** (planificación semanal). `y_h = 1` si las emergencias del cantón en t+h superan el **P90 de ese cantón y
día de la semana**, calculado solo con el período de entrenamiento del modelo. La salida no moviliza recursos: es
una **alerta al responsable operativo del cantón para revisión humana y posible coordinación preventiva**.

```
fuente (datosabiertos.gob.ec) → Raw/Bronze → Silver → Gold → OBT (Snowflake)   ← PSet 2 (Kestra, dbt, Spark)
→ EDA y modelo → registro (MLflow)                                              ← PSet 3
→ API → simulación por lotes → monitoreo → reentrenamiento con aprobación humana ← PSet 4
```

![Arquitectura](docs/arquitectura.png)

La **corrida de entrega L12–L23** registró **37.632 predicciones** y etiquetas completas hasta L22. Frente a la regla estacional, el modelo evitó **120 omisiones a t+3** y **70 a t+7**, con 478 y 246 alertas adicionales. A igual número de alertas, evitó 16 y 13 omisiones respectivamente. En una prueba aislada, dos lotes consecutivos con desempeño bajo activaron el reentrenamiento hasta la pausa de aprobación. [Evidencia de la corrida y de la prueba](docs/evidencia/README.md)

La simulación histórica de 36 lotes, de marzo a octubre de 2026, evitó 14,2 % y 8,7 % de las omisiones de la regla con 1,96 y 1,57 veces tantas alertas. Los resúmenes históricos y los resultados de entrega se analizan en secciones distintas del notebook 07. [Simulación histórica](docs/evidencia/historica_36_lotes/)

## Contenido

| Carpeta / archivo | Qué es |
|---|---|
| `docker-compose.yml` | Kestra (+ Postgres), Spark, dbt, MLflow (+ Postgres), API y tablero, con perfiles por fase |
| `.env.example` | plantilla de variables (copiar a `.env`; `.env` nunca va a Git) |
| `kestra/ingesta.yml`, `kestra/flows/` | ingesta mensual y transformación del PSet 2 (`ingest_month`, `transform`, `run_all`, …) |
| `kestra/produccion_lotes.yml`, `monitoreo.yml`, `reentrenamiento.yml` | simulación por lotes, monitoreo y reentrenamiento con pausa de aprobación |
| `kestra/imagen_python/Dockerfile` | imagen local con las dependencias de las tareas Python de Kestra |
| `dbt/`, `spark/`, `docker/` | capas Silver/Gold (dbt) y OBT (Spark) del PSet 2 |
| `src/` | `datos.py`, `validacion.py`, `pipeline.py`, `experimento.py` (PSet 3); `produccion.py`, `lotes.py`, `simulacion.py`, `reentrenar.py` (PSet 4) |
| `api/` | FastAPI: `main.py`, `esquemas.py` (Pydantic), `modelos.py` (alias con caché), `registro.py` (PREDICCIONES), `Dockerfile` |
| `monitoreo/` | `deriva.py` (PSI, KS, χ²), `alertas.py`, `ejecutar.py`, `config_alertas.yml` (umbrales), referencias de entrenamiento |
| `tablero/` | tablero Streamlit (lote por lote, con alertas y reentrenamientos marcados) |
| `notebooks/01–05` | EDA, features, líneas base y candidatos, tuning, selección (PSet 3) |
| `notebooks/06_simulacion_produccion.ipynb`, `07_analisis_monitoreo.ipynb` | resultados de la simulación; monitoreo, ética y resultado de negocio |
| `notebooks/pset3/06_reproduccion.ipynb` | reproducción del PSet 3 (carga `@champion` y reproduce la métrica) |
| `scripts/` | exportaciones, carga de lotes, demostraciones y diagramas (ver abajo) |
| `tests/` | pytest (205 pruebas): contrato, modelo, comportamiento, respaldo, monitoreo, reentrenamiento… |
| `docs/` | evidencia en CSV, figuras, memo, presentación, `cambios.md`, `historial/` |

Los workflows de entrega están en [`proyecto_final/.github/workflows/`](.github/workflows/).
GitHub Actions ejecuta las copias idénticas de [`/.github/workflows/`](../.github/workflows/) de la raíz
del repositorio, con contexto de construcción en `proyecto_final/`. `ci.yml` prueba cada push y PR.
`cd.yml` publica `ghcr.io/junilai/pset4-api:<sha del commit>` con CI en verde al actualizar `main`
o crear un tag `api-v*`.

### Continuidad con el PSet 3

Los notebooks `01_eda` a `05_seleccion` conservan las celdas del PSet 3 original, commit
[`901e96a`](https://github.com/FelipeRodriguez04/pset_3/tree/901e96a2e2c03ad34f4095caeb6508cbd9bcff80).
Se actualizaron las salidas de `01` y `02` durante la verificación local. `03`, `04` y `05` conservan
sus salidas originales de candidatos, tuning y selección. `notebooks/pset3/06_reproduccion.ipynb`
conserva la verificación del Registry y ajusta la ruta de importación a su nueva ubicación. El
PSet 4 incorpora `06_simulacion_produccion.ipynb` y `07_analisis_monitoreo.ipynb`, que reutilizan
el resultado de selección y la preparación de variables del PSet 3.

## Requisitos

- **Docker Desktop** con **~5 GB de memoria** para la demo (perfil `todo`); en el uso diario basta un perfil por fase.
  Probado en un Mac M3 de 8 GB.
- **Python 3.11** (recomendado [`uv`](https://docs.astral.sh/uv/)).
- Una cuenta de **Snowflake** (la usan Kestra, la API, el monitoreo y el tablero).
- Opcional (solo notebook 03 del PSet 3): Ollama nativo con `qwen2.5:3b`.

## 1. Variables de entorno y Snowflake

```bash
cd proyecto_final
cp .env.example .env
```

Completar en `.env` (no se versiona):

| Variable | Para qué |
|---|---|
| `SNOWFLAKE_ACCOUNT` | identificador `ORGANIZACION-CUENTA` (`SELECT CURRENT_ORGANIZATION_NAME(), CURRENT_ACCOUNT_NAME();`) |
| `SNOWFLAKE_ADMIN_USER`, `SNOWFLAKE_ADMIN_PASSWORD` | tu usuario con `ACCOUNTADMIN` (el **login_name**, `SHOW USERS;`); solo lo usa el flow `snowflake_setup` y la creación del esquema `PRODUCCION` |
| `SNOWFLAKE_USER`, `SNOWFLAKE_PASSWORD`, `SNOWFLAKE_ROLE`, `SNOWFLAKE_WAREHOUSE`, `SNOWFLAKE_DATABASE` | usuario de servicio que crea `snowflake_setup` (`ECU911_USER`, `ECU911_ROLE`, `ECU911_WH`, `ECU911`); la contraseña la inventas tú |
| `KESTRA_ADMIN_USER`, `KESTRA_ADMIN_PASSWORD`, `KESTRA_DB_PASSWORD` | UI de Kestra (usuario con formato de email) y su Postgres |
| `MLFLOW_DB_PASSWORD`, `MLFLOW_TRACKING_URI` | Postgres de MLflow; `http://localhost:5001` desde el host |
| `API_TAG` | `local` (imagen construida aquí) o el sha publicado en GHCR (`ghcr.io/junilai/pset4-api:<sha>`) |
| `ADMIN_TOKEN` | token del endpoint `POST /admin/respaldo` (genera uno: `python -c "import secrets; print(secrets.token_hex(16))"`) |
| `REGISTRO` | `snowflake` (producción) o `archivo` (sin Snowflake, como en CI) |
| `MODO_RESPALDO` | `0`; `1` arranca la API usando la regla de negocio en lugar del modelo |

> Contraseñas con `$`: escríbelas entre comillas simples (`CLAVE='a$b'`), porque Docker Compose interpreta `$`.

Objetos en Snowflake: `ECU911.BRONZE`, `SILVER`, `GOLD`, `OBT` (PSet 2) y `ECU911.PRODUCCION` (PSet 4: `LOTES`,
`LOTES_TARGET`, `LOTES_ENVIOS`, `PREDICCIONES`, `EVALUACION`, `MONITOREO`, `ALERTAS`, `REENTRENAMIENTOS`). Las tablas
de `PRODUCCION` se crean solas (`CREATE TABLE IF NOT EXISTS`) la primera vez que se escriben.

## 2. Levantar la infraestructura

Cada servicio pertenece a un perfil (sin perfil no arranca nada):

```bash
docker compose --profile ingesta up -d   # Kestra, Postgres, Spark master/worker, dbt (PSet 2)
docker compose --profile ml up -d        # MLflow (+ Postgres), API (puerto 8000) y tablero (8501)
docker compose --profile todo up -d      # todo a la vez (demo; Docker con ~5 GB)
```

| Servicio | URL |
|---|---|
| Kestra | http://localhost:8080 (credenciales `KESTRA_ADMIN_*` del `.env`) |
| MLflow | http://localhost:5001 (el 5000 lo usa AirPlay en macOS) |
| API | http://localhost:8000/salud · `/modelo` · `POST /predecir` · documentación en `/docs` |
| Tablero | http://localhost:8501 |
| Spark | http://localhost:8090 (UI del master) · 8091 (worker) |

- El proyecto de Compose se llama `pset2`: reutiliza los volúmenes `pset2_mlflow-db-data` y `pset2_mlflow-artifacts`
  (Model Registry). **Nunca** usar `docker compose down -v`: borra el Registry y el historial de Kestra. Para
  apagar: `docker compose --profile todo stop` (o `down` sin `-v`).
- `kestra-init` importa los flows (`kestra/flows/*.yml` y `kestra/*.yml`) y sube como archivos del namespace
  `ecu911` el proyecto dbt, el job de Spark, `src/`, `monitoreo/` y la tabla P90 de la API.
- **Imagen Python de Kestra** (una vez, ~3 min, ~1 GB). `produccion_lotes`, `monitoreo` y `reentrenamiento` corren
  sus tareas en esta imagen local (`pullPolicy: NEVER`), sin instalar paquetes en cada ejecución:

  ```bash
  docker build -t pset4-kestra-python:local kestra/imagen_python
  ```

- Si `docker compose up --build` se queda colgado (buildx bake), construir con `COMPOSE_BAKE=false` o con
  `docker build` y levantar con `--no-build`.

## 3. Pruebas

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt     # completo (notebooks del PSet 3 incluidos)
REGISTRO=archivo .venv/bin/python -m pytest                       # 205 pruebas, sin Snowflake ni MLflow
```

Para replicar el CI basta `requirements-ci.txt` (sin torch/timesfm). Las pruebas cubren: contrato de la API
(válida → 200; faltante, tipo incorrecto, categoría desconocida y lista mixta → 422 con el campo/índice), el modelo
exportado en `tests/fixtures/` reproduce su PR-AUC en una muestra fija de 5,000 filas, reglas de comportamiento,
respaldo, alias movido en caliente, Snowflake caído al registrar, lotes sin target, monitoreo y reentrenamiento.

## 4. Reproducir desde cero, en orden

Los pasos 4.1–4.3 son del PSet 2, 4.4–4.6 del PSet 3 y 4.7–4.11 del PSet 4. Comandos desde `proyecto_final/`.

### 4.1 Fuente → Raw/Bronze → Silver → Gold → OBT (histórico)

```bash
docker compose --profile ingesta up -d
```

Kestra → Flows → `ecu911.run_all` → **Execute** con `desde = 2021-07`, `hasta = 2026-08`, `setup = true`
(crea los objetos de Snowflake, carga Bronze mes a mes con retries y corre `transform`: dbt Silver/Gold + tests,
Spark OBT y reconciliación). Detalle, backfill y problemas conocidos: [`docs/pipeline_pset2.md`](docs/pipeline_pset2.md);
modelo dimensional: [`docs/modelo_dimensional.md`](docs/modelo_dimensional.md). Gold incluye el hecho diario que consume Spark y el hecho analítico con dimensión de servicio.

```sql
SELECT COUNT(*), COUNT(DISTINCT COD_CANTON, FECHA), MAX(FECHA) FROM ECU911.OBT.OBT_EMERGENCIAS_CANTON_DIA;
-- 422,912 | 422,912 | 2026-08-31   (antes de los meses nuevos)
```

### 4.2 Meses nuevos (sep–oct 2026) con la misma tubería

Kestra → Flows → `ecu911.ingesta` → **Execute** con `meses = ["2026-09","2026-10"]` (es el valor por defecto):
un subflow `ingest_month` por mes y un solo `transform` al final.

Octubre de 2026 llega con +60 % de volumen diario; quedó declarado como período anómalo aceptado
(`periodos_anomalos` en `dbt/dbt_project.yml`) para que pase el test de estabilidad. OBT resultante
mar–oct 2026: 54,880 filas = 224 cantones × 245 días.

### 4.3 Snapshots de la OBT

```bash
.venv/bin/python -c "from src.datos import descargar_snapshot; descargar_snapshot(hasta='2026-08-31')"   # entrenamiento (PSet 3)
.venv/bin/python scripts/snapshot_produccion.py                                         # producción (mar–oct 2026)
```

El corte de `data/obt_snapshot.parquet` excluye septiembre y octubre y deja sin etiqueta los objetivos posteriores al 31 de agosto. El notebook separa entrenamiento y prueba dentro de ese período. El archivo `data/obt_produccion.parquet` cubre marzo a octubre para la simulación. Ambos se generan localmente.

### 4.4 EDA y modelo (PSet 3)

```bash
docker compose --profile ml up -d mlflow      # MLflow + su Postgres
```

Notebooks `01_eda` → `02_features` → `03_baseline_candidatos` → `04_tuning` → `05_seleccion`, de uno en uno, con
**Restart → Run All** (o `jupyter nbconvert --to notebook --execute --inplace <nb>`). El 03 necesita Ollama y tarda
2–3 h (TimesFM); el 04 es reanudable (Optuna en `data/optuna.db`).

### 4.5 Registro

El notebook 05 registra los modelos HistGradientBoosting `ecu911-t3-modelo` y `ecu911-t7-modelo` en el experimento `ecu911-demanda-alta`. MLflow asigna la versión según el historial del registro. La API consulta el alias `champion` de cada modelo.

| Simulación | Horizonte | Versión usada | `run_id` de MLflow |
|---|---|---|---|
| Entrega (L12–L23) | t+3 | v3 | `45820962df5c49ff97323c6ca1159656` |
| Entrega (L12–L23) | t+7 | v2 | `b6ca6f95c96248d69037ac2f7c2d9658` |
| Histórica (L01–L36) | t+3 | v1 | `8ef2ae5e31c94cdd856e635b91acf08f` |
| Histórica (L01–L36) | t+7 | v1 | `08a437000d7a4e0ba1d84d8f16d784ab` |

Ambos horizontes usan el mismo snapshot dentro de cada simulación. Para comprobarlo, busca el `run_id` en el CSV correspondiente y compara `params.dataset_sha256` con el resultado de `shasum -a 256 data/obt_snapshot.parquet`.

- [Entrega](docs/corridas.csv) · `725004378f1652cf17cab1051de40353bd4f89db92d9607d0fdb985d0163364e`
- [Histórica](docs/evidencia/historica_36_lotes/corridas.csv) · `ff042a2e8d3bbef0555c5658f546f3a44b59df069d415b102ea13e91cb5a6c90`

El [notebook de reproducción](notebooks/pset3/06_reproduccion.ipynb) carga el modelo que tenga el alias `champion` al ejecutarlo.

### 4.6 Artefactos versionados que usa producción

```bash
.venv/bin/python scripts/exportar_p90.py            # api/p90_entrenamiento.csv + api/categorias.json (respaldo y validación)
.venv/bin/python scripts/exportar_fixtures.py       # tests/fixtures/: modelo champion + muestra fija (CI)
.venv/bin/python scripts/exportar_referencia.py     # monitoreo/referencia_t{3,7}.parquet (base del PSI)
.venv/bin/python scripts/calcular_desv_negocio.py   # media/desv. de la tasa de FN de la CV -> config_alertas.yml
```

`calcular_desv_negocio.py` debe correr **antes del primer lote** (sin esos valores el disparador falla a propósito).

### 4.7 API

```bash
docker compose --profile ml up -d             # mlflow, mlflow-db, api, tablero
curl localhost:8000/salud                     # {"estado":"ok","modelos":{"3":true,"7":true},"modo_respaldo":false}
curl localhost:8000/modelo                    # nombre, versión, alias y run_id por horizonte
curl -X POST localhost:8000/predecir -H 'Content-Type: application/json' -d @docs/ejemplos/prediccion_valida.json
curl -X POST localhost:8000/predecir -H 'Content-Type: application/json' -d @docs/ejemplos/prediccion_invalida.json  # 422
```

La API carga `models:/ecu911-t{h}-modelo@champion`, resuelve el alias con caché de 30 s (un rollback o una promoción
se ve sin reconstruir la imagen), valida con Pydantic, aplica el umbral de producción (0.14057 / 0.15664), devuelve la
acción del PSet 1 y registra cada predicción en `ECU911.PRODUCCION.PREDICCIONES` (si Snowflake falla, en
`api/logs/predicciones_respaldo.jsonl`). Con `API_TAG=<sha>` el compose usa la imagen publicada en GHCR.

### 4.8 Simulación por lotes

```bash
.venv/bin/python scripts/cargar_lotes.py --origen data/obt_produccion.parquet --dry-run   # conteos
.venv/bin/python scripts/cargar_lotes.py --origen data/obt_produccion.parquet             # LOTES + LOTES_TARGET
```

36 lotes semanales (semana ISO de la fecha de ejecución `t`; L01 = 1 de marzo, L36 = 26–31 de octubre), 224 cantones
× 7 días por lote y horizonte. **Deriva inducida** desde L20 hasta el final: ×0.6 en las variables de volumen de 112 de
224 cantones (semilla 42), sin tocar el target. Luego, **en orden**, un lote por ejecución:

```bash
docker compose --profile ml up -d && docker compose --profile ingesta up -d kestra kestra-init   # sin Spark
.venv/bin/python scripts/ejecutar_lotes.py --hasta 36
```

La corrida de entrega se ejecutó desde una tabla de resultados limpia con `.venv/bin/python scripts/ejecutar_lotes.py --desde 12 --hasta 23`. Para repetir la prueba de desempeño tras esa corrida, importar los flows actualizados y ejecutar `.venv/bin/python -m scripts.probar_disparo_desempeno` desde `proyecto_final/`. La prueba crea el esquema nuevo `PRODUCCION_PRUEBA`, registra un modelo de prueba y deja el candidato en pausa para revisión.

Cada ejecución envía el lote a la API (bloques de 1,000), revela el target solo de los lotes ya maduros (todas sus
filas con `t+h` publicado) y lanza `monitoreo`. Resumen: `notebooks/06_simulacion_produccion.ipynb`.

### 4.9 Monitoreo y tablero

`kestra/monitoreo.yml` corre tras cada lote (`python -m monitoreo.ejecutar <lote>`): métricas de sistema, modelo,
datos (PSI con KS/χ² de respaldo) y desempeño, en `MONITOREO`, y alertas con la plantilla en `ALERTAS` y en el log de
Kestra. Umbrales en `monitoreo/config_alertas.yml`. Tablero: http://localhost:8501 (lee Snowflake; si no responde,
usa los CSV de `docs/`).

### 4.10 Reentrenamiento con aprobación humana

`monitoreo` lanza `reentrenamiento` (por desempeño o cada 8 lotes por calendario). El flow entrena el challenger con
la ventana (train del PSet 3 + lotes con target, peso 3 a los 8 más recientes), lo compara con el champion en el lote
madurado más reciente, registra la recomendación y **se detiene en la pausa `aprobacion`**. La promoción exige una evaluación favorable, aprobación humana con motivo y el mismo modelo activo que se evaluó. Para decidir: UI de
Kestra → la ejecución → **Resume** (`aprobar`, `motivo`, `decidido_por`), o:

```bash
curl -u "$KESTRA_ADMIN_USER:$KESTRA_ADMIN_PASSWORD" -X POST \
  -F aprobar=false -F motivo="..." -F decidido_por="responsable del modelo" \
  http://localhost:8080/api/v1/main/executions/<id>/resume
```

También se puede lanzar a mano: Kestra → `ecu911.reentrenamiento` → Execute (`h`, `motivo`).

### 4.11 Evidencia, análisis y demostraciones

```bash
.venv/bin/python scripts/exportar_evidencia.py                       # CSV de docs/ (Snowflake + MLflow; necesita data/obt_snapshot.parquet)
jupyter nbconvert --to notebook --execute --inplace notebooks/07_analisis_monitoreo.ipynb
.venv/bin/python scripts/demo_operacion.py respaldo                    # interruptor de respaldo on -> off
.venv/bin/python scripts/generar_diagramas.py                          # docs/arquitectura.png, modelo_dimensional.png, figuras de la presentación
```

Para probar el rollback, elige en MLflow una versión registrada de t+3 distinta de la activa. Ejecuta `.venv/bin/python scripts/demo_operacion.py rollback --h 3 --version <versión>` con ese número. El script restaura la versión previa. En la demostración histórica se pasó de v1 a v6 y se volvió a v1. Usa `scripts/estado_demo.py` solo para restablecer esa demostración histórica, ya que por defecto asigna v1 a ambos horizontes.

[Video final narrado (6:13)](https://github.com/junilai/pset4/releases/tag/demo-pset4-final).

## Evidencia en `docs/`

| Archivo | Contenido |
|---|---|
| `corridas.csv` | todas las corridas del experimento (`mlflow.search_runs`): 211 corridas en el experimento de la cuenta de entrega, incluidas 3 de reentrenamiento |
| `reentrenamientos.csv` | solo las corridas con `fase = reentrenamiento` (versión del Registry y decisión) |
| `decisiones_reentrenamiento.csv` | tabla `REENTRENAMIENTOS`: ciclo de cada reentrenamiento (disparo → recomendación → decisión humana y motivo) |
| `predicciones_resumen.csv` | resumen por lote y horizonte de las 37.632 predicciones L12–L23 |
| `predicciones.csv` | 37.632 filas individuales de la corrida L12–L23 exportadas de Snowflake |
| `monitoreo.csv`, `alertas.csv` | tablas `MONITOREO` y `ALERTAS` completas |
| `evaluacion_resumen.csv` | `EVALUACION` resumida por lote, horizonte y grupo (región, cuartil de volumen, cantones con deriva) |
| `evidencia/*.json` | rollback, respaldo y ejecuciones de reentrenamiento por calendario y desempeño |
| `figuras/`, `resultados/` | figuras y tablas de los notebooks |
| `PSet4_memo_…pdf`, `PSet4_presentacion_…pdf` | documento técnico y presentación ejecutiva |
| `cambios.md` | observaciones de los PSets 1–3, qué cambió y dónde; decisiones actualizadas |
| `historial/` | memos de los PSets 1–3 y pitch del PSet 1 |

Los CSV principales y las salidas del notebook 06 corresponden a L12–L23. El histórico de 36 lotes se conserva con sus versiones e identificadores originales en [docs/evidencia/historica_36_lotes/](docs/evidencia/historica_36_lotes/). El notebook 07 analiza ambos períodos y documenta la [prueba de desempeño en un esquema aislado](docs/evidencia/disparo_desempeno.json).

**Trazabilidad** de una predicción: `PREDICCIONES.VERSION_MODELO` y `RUN_ID` → corrida en MLflow (`dataset_sha256`,
`fecha_corte`, `tabla_origen` = `ECU911.OBT.OBT_EMERGENCIAS_CANTON_DIA`) → OBT construida por Spark desde
`GOLD.FCT_EMERGENCIAS_CANTON_DIA`, `DIM_CANTON` y `DIM_FECHA`.

## Problemas conocidos

| Síntoma | Solución |
|---|---|
| Kestra reinicia con `password authentication failed for user "kestra"` | `docker compose exec postgres sh -c 'psql -U kestra -d kestra -c "ALTER USER kestra PASSWORD '"'"'$POSTGRES_PASSWORD'"'"';"'` y `docker compose restart kestra` |
| Kestra se reinicia solo tras dormir la Mac (`Fatal error while polling ... queue`) | vuelve sano solo; revisar que no queden ejecuciones a medias antes de seguir |
| Un reentrenamiento queda en cola (`QUEUED`) | el flow permite uno a la vez y la pausa sin límite retiene el turno: decidir el que está en pausa |
| Disco lleno durante la ingesta | Kestra/Postgres dejan de responder; liberar espacio (`docker builder prune`, caché de `uv`) y relanzar `transform` |
| `Incorrect username or password` en Snowflake | usar el `login_name`; contraseñas con `$` entre comillas simples |
| `localhost:5000` no responde | MLflow está en el **5001** |

## Documentos

- Documento técnico: [`docs/PSet4_memo_Tierra_Rodriguez_Rodriguez_Cadena_Jarrin.pdf`](docs/PSet4_memo_Tierra_Rodriguez_Rodriguez_Cadena_Jarrin.pdf)
- [Anexo técnico de la presentación](docs/evidencia/PSet4_presentacion_anexo_Tierra_Rodriguez_Rodriguez_Cadena_Jarrin.pdf)
- Presentación ejecutiva: [`docs/PSet4_presentacion_Tierra_Rodriguez_Rodriguez_Cadena_Jarrin.pdf`](docs/PSet4_presentacion_Tierra_Rodriguez_Rodriguez_Cadena_Jarrin.pdf)
- [Cobertura, estabilidad del P90 y validación operativa](docs/validacion_operativa.md)
- Historial: [`docs/historial/`](docs/historial/) · Cambios: [`docs/cambios.md`](docs/cambios.md)
