# Imagen de la API de predicción. Contexto de build: proyecto_final/
#   docker build -f api/Dockerfile -t ghcr.io/junilai/pset4-api:local .
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/app
WORKDIR /app

COPY api/requirements.txt /app/api/requirements.txt
RUN pip install --no-cache-dir -r api/requirements.txt

COPY api/ /app/api/
COPY src/ /app/src/

EXPOSE 8000
# Un solo worker: el interruptor de respaldo vive en app.state.
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
