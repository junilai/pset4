# Imagen del tablero Streamlit. Contexto de build: proyecto_final/
#   docker build -f tablero/Dockerfile -t pset4-tablero:local .
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app

COPY tablero/requirements.txt /app/tablero/requirements.txt
RUN pip install --no-cache-dir -r tablero/requirements.txt

COPY tablero/ /app/tablero/
COPY monitoreo/config_alertas.yml /app/monitoreo/config_alertas.yml
# Respaldo sin Snowflake: compose monta ./docs en /app/docs (CSV de scripts/exportar_evidencia.py).

EXPOSE 8501
CMD ["streamlit", "run", "tablero/app.py", "--server.port", "8501", "--server.address", "0.0.0.0", "--server.headless", "true"]
