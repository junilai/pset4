# Proyecto final ECU 911 · Días de alta demanda por cantón (t+3)

El sistema predice, al cierre de cada día y para cada uno de los 224 cantones, si en **t+3** el volumen
de emergencias superará su P90 histórico para ese día de la semana. Con esa alerta, la jefatura
de operaciones puede preparar refuerzos con anticipación. El proyecto reúne los PSets 1 a 4:

```
Portal Datos Abiertos ─Kestra─► Snowflake BRONZE ─dbt─► SILVER ─dbt─► GOLD ─Spark─► OBT
                                                                                     │
        notebooks 01-05 (EDA, features, candidatos, tuning, selección) ◄────────────┘
                     │ MLflow: experimento + Model Registry (alias champion / challenger)
                     ▼
   Kestra produccion_lotes ──► API FastAPI (models:/ecu911-modelo@champion) ──► ML.PREDICCIONES
                     │                                                             │
                     ▼                                                             ▼
   Kestra monitoreo (PSI, KS/chi², desempeño con target diferido) ──► ML.MONITOREO / ML.ALERTAS ──► tablero
                     │ alerta de desempeño o calendario
                     ▼
   Kestra reentrenamiento ──► challenger en MLflow ──► PAUSA (aprobación humana) ──► alias champion
```

| Servicio | URL |
|---|---|
| Kestra (orquestación) | http://localhost:8080 |
| MLflow (experimentos y registro) | http://localhost:5000 |
| API de predicción (Swagger) | http://localhost:8000/docs |
| Tablero de monitoreo | http://localhost:8501 |
| Spark master | http://localhost:8090 |

## Estructura

```
proyecto_final/
├── docker-compose.yml       Kestra, dbt, Spark, MLflow, API y tablero (un solo comando)
├── .env.example             plantilla de variables (copiar a .env; .env nunca se sube)
├── requirements.txt         entorno local (notebooks, scripts, pruebas)
├── .github/workflows/       ci.yml (pruebas + imagen) y cd.yml (publica en GHCR tras merge a main)
├── kestra/                  ingesta.yml, produccion_lotes.yml, monitoreo.yml, reentrenamiento.yml
│   └── pset2/               subflujos del PSet 2 (setup, ingest_month, dbt_build, spark_obt, ...)
├── dbt/  spark/  docker/dbt PSet 2: SILVER, GOLD (star schema) y OBT
├── src/                     datos.py, pipeline.py (PSet 3), operacion.py, simulacion.py,
│                            reentrenar.py, snowflake_io.py, exportar_evidencia.py
├── notebooks/               01-05 (PSet 3), 06_simulacion_produccion, 07_analisis_monitoreo
├── api/                     Dockerfile, main.py, esquemas.py, modelo.py, registro.py, recursos/
├── monitoreo/               deriva.py (PSI/KS/chi²), alertas.py, monitorear.py, referencia.py/.json
├── tablero/app.py           Streamlit
├── tests/                   contrato, modelo, comportamiento, respaldo; fixtures/ (modelo exportado)
└── docs/                    cambios.md, corridas.csv, predicciones.csv.gz, versiones_modelo.csv, demo_operacion.md, monitoreo.csv, alertas.csv,
                             reentrenamientos.csv, memo y presentación, historial/ (memos PSets 1-3)
```

## Requisitos

- Docker Desktop con contenedores Linux (probado con Docker 29.9, Compose v5; 8 GB de RAM asignados).
- Una cuenta de Snowflake con un usuario ACCOUNTADMIN (solo para el setup inicial).
- Python 3.12 para los notebooks y las pruebas locales:
  ```powershell
  uv venv --python 3.12 .venv
  uv pip install --python .venv -r requirements.txt --index-strategy unsafe-best-match
  ```

## 1. Configuración

```powershell
copy .env.example .env          # macOS/Linux: cp .env.example .env
```

Completar en `.env`:
- `SNOWFLAKE_ADMIN_USER`, `SNOWFLAKE_ADMIN_PASSWORD` y `SNOWFLAKE_ACCOUNT` (formato `orgname-accountname`).
- `SNOWFLAKE_PASSWORD` del usuario técnico `ECU911_USER`, que crea el flujo de setup.
- `ADMIN_TOKEN`, el token de los endpoints `/admin/*` de la API. Se genera con
  `python -c "import secrets; print(secrets.token_urlsafe(24))"`.
- Cambiar las contraseñas de ejemplo de Kestra y MLflow.

La conexión a Snowflake la usan Kestra, dbt, Spark, la API (que registra predicciones), los
scripts de `src/` y el tablero, todos con las mismas variables. Sin Snowflake, los notebooks
leen el CSV de respaldo de `data/` y la API registra en CSV.

## 2. Levantar la infraestructura

```powershell
$env:COMPOSE_BAKE="false"; docker compose up -d --build     # Windows (evita el error "failed to execute bake")
docker compose up -d --build                                # macOS / Linux
docker compose ps -a                                        # dbt y kestra-init "Exited (0)"; el resto "Up/healthy"
docker compose logs kestra-init                             # "Todos los flows desplegados."
```

Para usar la imagen publicada por `cd.yml` en lugar de construirla, en `.env` poner
`API_IMAGE=ghcr.io/<owner>/ecu911-api:<sha>` y ejecutar `docker compose up -d --no-build`.

## 3. Orden de ejecución completo (desde cero)

| # | Paso | Cómo | Resultado esperado |
|---|---|---|---|
| 1 | **Fuente → Raw → Bronze → Silver → Gold → OBT** | Kestra → `ecu911.ingesta` → Execute (`desde=2021-07`, `hasta=2026-08`, `setup=true`). Hace setup de Snowflake (incluye el esquema ML), ingesta de 62 meses, dbt y Spark | BRONZE 17.680.253 filas; GOLD 422.912; OBT 422.912 × 37 (~15-25 min) |
| 2 | **EDA y modelo** | `notebooks/01` a `05` (Restart + Run All). Leen la OBT de Snowflake | 101 corridas en MLflow; tuning de 90 configuraciones |
| 3 | **Registro** | El notebook 05 registra `ecu911-modelo`. En el PSet 4 el champion es la v2 (HGB): ver `docs/cambios.md` | Alias `champion` → v2 |
| 4 | **Referencia y fixtures** | `python -m monitoreo.referencia` y `python -m tests.fixtures.exportar_fixtures` | `monitoreo/referencia.json`, `api/recursos/`, `tests/fixtures/` |
| 5 | **API** | Se levanta con compose. Probar en http://localhost:8000/docs | `GET /salud` → `modelo_cargado: true` |
| 6 | **Simulación** | Kestra → `ecu911.produccion_lotes` → Execute con `preparar=true`, `reiniciar=true` | 12 lotes en `ML.PREDICCIONES` (81.760 filas) |
| 7 | **Monitoreo** | Corre solo después de cada lote (subflujo `ecu911.monitoreo`). Tablero: http://localhost:8501 | `ML.MONITOREO`, `ML.ALERTAS`; el lote 10 (deriva) dispara alertas |
| 8 | **Reentrenamiento** | Lo dispara el monitoreo (desempeño o calendario). La ejecución de `ecu911.reentrenamiento` queda **en pausa**: en Kestra → Executions → Resume con `aprobar=true/false`, motivo y responsable | Corrida `fase=reentrenamiento` en MLflow; versión con alias `challenger`; si se aprueba, pasa a `champion` |
| 9 | **Evidencia** | `python -m src.exportar_evidencia` y notebooks `06` y `07` | `docs/*.csv` y gráficos |

## 4. Operación de la API

```powershell
curl http://localhost:8000/salud
curl http://localhost:8000/modelo
curl -X POST http://localhost:8000/predecir -H "Content-Type: application/json" -d "@tests/ejemplo_solicitud.json"
```

- **Rollback (sin reconstruir la imagen):** `python -m src.reentrenar rollback --version 2` mueve el alias
  `champion`. La API lo detecta en 30 s como máximo y `GET /modelo` muestra la versión nueva.
- **Interruptor de respaldo:**
  `curl -X POST localhost:8000/admin/respaldo -H "X-Admin-Token: <ADMIN_TOKEN>" -H "Content-Type: application/json" -d "{\"activar\": true}"`.
  Desde ese momento las respuestas traen `"respaldo": true` y la decisión de la regla estacional. Con
  `{"activar": false}` se vuelve al modelo. También se puede arrancar en respaldo con `MODO_RESPALDO=true` en `.env`.
- **Demostración completa:** `python -m src.demo_operacion` simula una promoción equivocada, hace el
  rollback y prueba el interruptor. El resultado queda en [docs/demo_operacion.md](docs/demo_operacion.md).

## 5. Pruebas

```powershell
.venv\Scripts\python -m pytest -v        # 29 pruebas, ~30 s, sin MLflow ni Snowflake
```

| Archivo | Qué cubre |
|---|---|
| `tests/test_contrato.py` | Esquema igual a la firma de MLflow; 200 válido; 422 por campo faltante, tipo incorrecto, categoría desconocida, fuera de rango, campo extra |
| `tests/test_modelo.py` | El modelo exportado reproduce `test_pr_auc` registrado (0,3118149916) con tolerancia 1e-6; supera a la regla; la API devuelve lo mismo que el modelo |
| `tests/test_comportamiento.py` | Más emergencias recientes no bajan la probabilidad; historia muy baja no alerta; historia muy alta alerta; feriado en t+3 sube el riesgo; la fecha no cambia la predicción |
| `tests/test_respaldo.py` | Si el modelo no carga, se usa la regla estacional (`respaldo: true`); interruptor con token |

CI (`.github/workflows/ci.yml`) corre lo mismo en cada push y pull request, construye la imagen,
repite pytest dentro de ella y hace una prueba de humo del contenedor. CD (`cd.yml`) publica la
imagen en GitHub Container Registry con el hash del commit tras cada merge a `main` con CI en
verde. GitHub solo lee `.github/workflows/` en la **raíz del repositorio**: si `proyecto_final/` queda
como subcarpeta, mover `.github/` a la raíz y agregar `working-directory: proyecto_final`.

## 6. Apagar

```powershell
docker compose stop       # conserva todo (volúmenes de Kestra y MLflow); los datos viven en Snowflake
docker compose down -v    # borra también los volúmenes (se pierde el registro de MLflow local)
```
