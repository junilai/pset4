# Pulso operativo ECU 911

Proyecto Final de Ciencia de Datos. Equipo: Jarod Tierra, Felipe Rodríguez, Santiago Rodríguez, Juan Diego Cadena y Miguel Jarrín.

El equipo trabaja desde ramas individuales e integra por revisión. Mantén las credenciales y la OBT de trabajo en los lugares ignorados por Git.

El servicio estima si, dentro de **tres días**, la demanda de un cantón superará su P90 histórico para el día de la semana. Una alerta inicia revisión humana. La persona responsable contrasta la situación con el equipo operativo y decide si coordina refuerzo. El horizonte **t+7** se valida offline como opción para planificación semanal.

## Arranque

Desde la raíz de `proyecto_final/`, con Docker Desktop activo y Python 3.12:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip==26.3
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m src.configurar
docker compose config --quiet
docker compose up -d --build
docker compose exec api python -m api.seguridad mi_usuario --rol operador
```

`src.configurar` crea `.env` con secretos distintos y conservando las credenciales cloud vacías. Usa el comando de alta para rotar la contraseña de una cuenta o crear cuentas de lectura con `--rol lector`. La contraseña se lee de forma interactiva y se guarda como hash scrypt. El portal está en **http://127.0.0.1:8000**. Kestra en **http://127.0.0.1:8080** y MLflow en **http://127.0.0.1:5001** se administran desde el equipo anfitrión. El tablero Streamlit vive en la red del Compose. El portal autenticado es la entrada para las personas usuarias.

## Reproducción desde los datos de origen

1. **Fuente → Raw → Bronze.** Completa en `.env` la cuenta y los usuarios de Snowflake. Para el primer aprovisionamiento, usa el flujo `ecu911.snowflake_setup` con una cuenta autorizada. Retira sus credenciales administrativas al terminar y recrea Kestra. Ejecuta `ecu911.ingesta` con los meses deseados. Cada mes se carga con reemplazo idempotente, reintentos y registro de filas. Instrucciones y validaciones de origen en [pipeline de datos](docs/pipeline_pset2.md).
2. **Silver → Gold → OBT.** El mismo flujo llama a dbt y a Spark. Comprueba unicidad y cobertura de cantón-día, totales por servicios y joins según [modelo dimensional](docs/modelo_dimensional.md). Para agosto de 2026, los controles históricos de PSet 2 fueron 422.912 filas OBT y 17.678.093 emergencias con cantón válido. El script `sql/operacion.sql` crea las tablas operativas. Asigna `ECU911_OPS` a un usuario separado con lectura en OBT y permisos exclusivos de escritura en OPERACION.
3. **OBT → EDA → Modelo.** Ejecuta `python -c "from src.datos import descargar_snapshot; descargar_snapshot()"` con credenciales del pipeline. Usa el snapshot asociado a la corrida registrada. Para repetir los notebooks 01 a 05, instala `requirements-pset3.txt` con Python 3.12. El tercero usa Ollama local y TimesFM. Ejecuta cada notebook desde `notebooks/` con *Restart Kernel and Run All*. El anexo `06_reproduccion.ipynb` conserva la comprobación original de PSet 3. El snapshot exacto de ese registro tiene SHA-256 `ff042a2e8d3bbef0555c5658f546f3a44b59df069d415b102ea13e91cb5a6c90`.
4. **Registro → API.** Configura `MLFLOW_TRACKING_URI` para el registro autorizado en el host. El Compose incluye un registro independiente. Para traer el del equipo, restaura su backend y sus artefactos mediante la administración de MLflow, o apunta el servicio al registro autorizado en una red privada. El registro usa `models:/ecu911-t3-modelo@champion`. El servicio verifica contrato y metadatos y carga la versión inmutable detrás del alias. Genera el perfil de referencia con `python -m src.preparar data/obt_snapshot.parquet`. Establece `OPS_SOURCE=snowflake` y recrea API y Kestra.
5. **Simulación → Monitoreo.** Ejecuta `ecu911.produccion_lotes` en Kestra. El plan tiene nueve períodos. Cada lote lee predictores de la OBT con historial de 28 días. El valor observado para etiquetar se consulta cuando cierra el horizonte. Usa `incluir_inducido=true` para una prueba controlada. En Snowflake, esta opción requiere habilitar `ALLOW_INDUCED_DRIFT=1` al recrear la API en un almacén aislado de demostración. La outbox durable sincroniza por `MERGE` a Snowflake, incluida cada consulta individual. El flujo periódico recoge consultas entre lotes.
6. **Reentrenamiento → decisión.** Dos lotes maduros consecutivos con pérdida de desempeño, o el calendario mensual, pueden lanzar `ecu911.reentrenamiento`. Una persona revisa la comparación y proporciona decisión y justificación en la pausa. La promoción requiere tanto la regla cuantitativa como la autorización humana. El alias se revisa cada 15 segundos. Para rollback desde una consola administrativa con el URI correcto, confirma el número anterior en el registro y devuelve el alias con `MlflowClient().set_registered_model_alias("ecu911-t3-modelo", "champion", "<version_anterior>")`. Consulta `/modelo` después de la ventana de 15 segundos.

## Replay local con la OBT existente

La reconstrucción usa la OBT local del proyecto, los hiperparámetros de `main` del PSet 3 y el mismo umbral. Registra un `run_id` propio porque el archivo local y el snapshot original tienen distinto SHA-256. Usa una base de datos vacía para reproducir el registro desde cero.

```powershell
New-Item -ItemType Directory -Force runtime
$env:MLFLOW_TRACKING_URI = 'sqlite:///runtime/mlflow-replay.db'
$env:OBT_PATH = (Resolve-Path '../../../../Data_science_end_to_end/laboratorios/semana-09-sesion-01/data/obt_emergencias_canton_dia.csv').Path
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
.\.venv\Scripts\python.exe -m src.preparar $env:OBT_PATH --reconstruir-local
.\.venv\Scripts\python.exe -m src.replay local --reentrenar
.\.venv\Scripts\python.exe -m api.seguridad mi_usuario --rol operador
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --no-proxy-headers
```

Para ensayar en Docker con datos locales, copia el **mismo** CSV a `data/obt_local.csv`, configura `OBT_FILENAME=obt_local.csv` y `OPS_SOURCE=local`, y ejecuta el bootstrap por el host con `MLFLOW_TRACKING_URI=http://127.0.0.1:5001` y `--reconstruir-local`. Se genera el perfil en `data/`, montado en lectura. La simulación se inicia en Kestra y su dashboard se actualiza desde la API. El ajuste experimental por deriva inducida se ejecuta con `reentrenamiento`, motivo `investigacion_replay` y lote L09. Es un ejercicio de diagnóstico controlado. La producción dispara reentrenamiento por desempeño o calendario.

## API, controles y operación

El tablero permite cambiar entre umbral operativo y cupo de la regla en cada tramo semanal del lote. Muestra la proporción de picos junto con PR-AUC y señala alertas y revisiones en el gráfico. La latencia por solicitud HTTP aparece aparte de la latencia de inferencia batch. Los lotes históricos sin solicitudes HTTP dejan sus percentiles HTTP vacíos.

| Ruta | Acceso | Uso |
|---|---|---|
| `GET /salud` | Monitor | Disponibilidad y modelo cargado |
| `GET /modelo` | Lector u operador | Versión, alias, umbral, corrida y snapshot |
| `POST /predecir` | Operador | Probabilidad, decisión, ID, versión, latencia y respaldo |
| `GET /contrato` | Lector u operador | Contrato extendido para el formulario |
| `GET /tablero` | Lector u operador | Sistema, modelo, datos, alertas y reentrenamientos |
| `/interno/*` | Token de tarea, aprobación o lectura | Integración privada con Kestra y Streamlit |

`fecha` es metadato de operación. Las columnas restantes coinciden en nombres y orden con la firma de MLflow. Pydantic valida categorías conocidas, calendario, tipos y coherencia entre total y servicios. El ejemplo completo de solicitud y respuesta está en `docs/evidencia/api_rollback.json`.

Para forzar el respaldo, establece `FORZAR_RESPALDO=1` y ejecuta `docker compose up -d --no-deps api`. La regla alerta si el promedio de los cuatro días equivalentes supera el P90. Una predicción sin P90 utilizable pasa a revisión manual. La probabilidad queda nula cuando se aplica el respaldo.

Sesiones opacas revocables con cookies HttpOnly y SameSite Strict. Las mutaciones del navegador requieren origen exacto y token CSRF. Los tokens internos tienen funciones separadas. El backend limita intentos de acceso y tamaño del JSON. Mantén el registro y Kestra dentro del perímetro administrativo, especialmente por el socket de Docker y la carga de artefactos serializados de confianza. Para acceso compartido, configura un proxy HTTPS con hostname fijo, limita peticiones en el perímetro y permite únicamente las rutas de usuario. Pon `PUBLIC_ORIGIN` en HTTPS y añade el hostname en `ALLOWED_HOSTS`. Administra el acceso con cuentas separadas y rota secretos ante una exposición. El entorno académico no autoriza uso operacional real.

## Pruebas y CI/CD

```powershell
.\.venv\Scripts\python.exe -m pytest -q
docker compose config --quiet
node --check web/app.js
```

La fixture de 2.048 filas valida la réplica local. Además, las dos exportaciones originales de PSet 3 con la procedencia fijada en `tests/fixtures/pset3_original/procedencia.json` reproducen sus métricas sobre 5.000 filas por horizonte. La tolerancia absoluta de las exportaciones originales es 1e-6 en Linux y 3e-4 en Windows, donde se observó un orden distinto en algunas puntuaciones. El pipeline original t+3 también pasa por el contrato de la API y deja una fila trazable. `scripts/verify_local.py` comprueba cambio de versión y rollback en un registro de replay. `scripts/verificar_web.py` usa Playwright para la comprobación en Edge.

En Windows, una política de ejecución puede bloquear DLL de wheels de PyArrow o Pillow. Ejecuta la suite completa y la generación de notebooks en Linux, WSL o el runner de CI con las mismas dependencias si ocurre.

En GitHub, `proyecto_final/` debe ser la raíz del repositorio para que Actions reconozca `.github/workflows`. El workflow CI se activa en push y PR, instala dependencias, construye la API y ejecuta pytest. El workflow CD publica únicamente tras un push de `main` con CI en verde. Configura branch protection en GitHub para exigir CI en merges. Para usar GHCR, configura `API_IMAGE=ghcr.io/<dueño>/<repositorio>-api:<sha_del_commit>` y `API_PULL_POLICY=always`. El despliegue de código y la autorización de modelo son actos separados.

La rama `juandi` añade una imagen de revisión `preview-<sha>` si pasa CI. La imagen de revisión sirve para el equipo y conserva un identificador distinto del tag de producción.

## Entrega y evidencia

[Decisiones y correcciones](docs/cambios.md) · [Validaciones y cobertura de la rúbrica](docs/verificacion.md) · [Guion de demostración](docs/demo.md)

Los CSV distinguen los ocho lotes naturales y L09, con deriva inducida. El resultado del negocio se interpreta sobre los ocho lotes naturales. El gráfico y la tabla comparan las omisiones del modelo, de la regla y de no emitir avisos. El anexo `docs/historial/` conserva los memos previos. El CSV de corridas originales se conserva aparte del export del registro local. `python -m src.replay exportar` refresca el export desde el almacén local. `python -m src.replay exportar --snowflake --docs docs/evidencia_snowflake` exporta las tablas remotas con el rol autorizado. Los CSV de predicciones contienen agregados cantón-día y cobertura temporal. Se excluyen los archivos fuente y accesos de ejecución.

### Comparación de negocio y prueba de reentrenamiento

1. Lee [el análisis actualizado](notebooks/07_analisis_monitoreo.ipynb) y [el detalle semanal](docs/presupuesto_semanal.csv). El cupo de cada semana equivale a los avisos de la regla. El modelo ordena las observaciones por probabilidad. Esta evaluación retrospectiva sirve para estimar el beneficio con recursos fijos. Para alertas en el día habría que fijar un cupo disponible antes de tomar cada decisión.
2. Reproduce la comparación de campeones con `python -m src.comparar_campeones data/obt_local.csv`. [La tabla](docs/evidencia/comparacion_campeones.csv) usa la misma ventana del 1 de marzo al 23 de septiembre de 2026 y 46.368 cantón-día por comparación. La evaluación t+3 enfrenta original y réplica con las mismas etiquetas locales; t+7 tiene su propia fecha objetivo.
3. Para probar el disparador por desempeño, prepara una instancia de demostración de MLflow y una base operativa separada. Ejecuta `python -m src.replay estres --reentrenar --docs runtime/estres` con `OPS_DB` apuntando a esa nueva base y con `OBT_PATH` y `PERFIL_PATH` del replay local. E01 y E02 dejan el challenger pendiente de decisión. Para probar Kestra, levanta un proyecto Compose separado con `OPS_NETWORK` propio, `OPS_SOURCE=local`, `OPS_SCENARIO=estres` y un registro con la réplica. Ejecuta `ecu911.produccion_estres` y sigue su subflujo hasta la pausa. [Protocolo y evidencia](docs/mejoras.md).
