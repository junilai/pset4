# Imagen ecu911-api: servicio de predicción (FastAPI). La misma imagen ejecuta las tareas de
# Kestra de la operación del modelo (simulación, monitoreo, reentrenamiento) y el tablero.
# El MODELO no va dentro de la imagen: se carga en tiempo de ejecución desde MLflow por alias
# (models:/ecu911-modelo@champion), así que promover o hacer rollback no requiere reconstruirla.
#
# Construir (desde proyecto_final/):  docker build -f api/Dockerfile -t ecu911-api:local .
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    PYTHONIOENCODING=utf-8

WORKDIR /app
COPY api/requirements.txt api/requirements.txt
RUN pip install -r api/requirements.txt

COPY src/ src/
COPY monitoreo/ monitoreo/
COPY api/ api/
COPY tablero/ tablero/
COPY tests/ tests/
COPY pytest.ini .

# Commit de Git del código (trazabilidad de las corridas de reentrenamiento en MLflow)
ARG GIT_COMMIT=desconocido
ENV GIT_COMMIT=${GIT_COMMIT}

RUN useradd --create-home --uid 1000 ecu911 && mkdir -p /tmp/registro_api && chown -R ecu911 /app /tmp/registro_api
USER ecu911

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=40s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/salud')"
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
