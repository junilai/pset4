# Imagen local para las tareas Python de los flows produccion_lotes, monitoreo y reentrenamiento.
# Antes cada tarea instalaba sus dependencias con pip en `beforeCommands` (~1.5-2 min por tarea);
# con la imagen ya construida la tarea arranca directo. Las versiones son las mismas que instalaban
# los flows (unión de las tres listas): sklearn y mlflow iguales a las del champion.
#
# Construir (una vez, en la Mac donde corre Kestra; los flows usan pullPolicy: NEVER):
#   docker build -t pset4-kestra-python:local kestra/imagen_python
FROM python:3.11-slim

RUN pip install --no-cache-dir \
      pandas==3.1.1 \
      numpy==2.4.6 \
      pyarrow==26.0.1 \
      scipy==1.17.1 \
      scikit-learn==1.9.1 \
      mlflow==3.18.0 \
      snowflake-connector-python==5.2.0 \
      python-dotenv==1.2.4 \
      requests==2.34.2 \
      pyyaml==6.0.4
