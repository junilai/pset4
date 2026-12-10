"""
Exporta la evidencia de la operación a docs/ (CSV):

  docs/predicciones.csv.gz   ML.PREDICCIONES (una fila por predicción, con versión, run_id y latencia)
  docs/monitoreo.csv         ML.MONITOREO (métricas por lote, formato largo)
  docs/alertas.csv           ML.ALERTAS
  docs/corridas.csv          todas las corridas del experimento en MLflow (incluye reentrenamiento)
  docs/reentrenamientos.csv  solo las corridas con fase = 'reentrenamiento'
  docs/versiones_modelo.csv  versiones del registro con alias y etiquetas de decisión (estado, motivo, responsable)

Uso:  python -m src.exportar_evidencia
"""
from __future__ import annotations

import pandas as pd

from src import snowflake_io as sf
from src.datos import RAIZ, _cargar_env
from src.pipeline import EXPERIMENTO, NOMBRE_MODELO, configurar_mlflow

DOCS = RAIZ / "docs"


def main():
    _cargar_env()
    con = sf.conectar()
    try:
        for tabla, orden in [("PREDICCIONES", "LOTE, FECHA, COD_CANTON"), ("MONITOREO", "PASO, LOTE, TIPO, METRICA, FEATURE"),
                             ("ALERTAS", "PASO, LOTE, SEVERIDAD, ALERTA")]:
            df = sf.leer(f"SELECT * FROM {sf.ESQUEMA}.{tabla} ORDER BY {orden}", con)
            # PREDICCIONES pesa ~58 MB en CSV plano (JSON de entradas): se comprime para no pasar el límite de GitHub
            nombre = f"{tabla.lower()}.csv" + (".gz" if tabla == "PREDICCIONES" else "")
            df.to_csv(DOCS / nombre, index=False)
            print(f"docs/{nombre}: {len(df):,} filas")
    finally:
        con.close()

    mlflow = configurar_mlflow()
    corridas = mlflow.search_runs(experiment_names=[EXPERIMENTO], max_results=10_000)
    corridas = corridas.sort_values("start_time")
    corridas.to_csv(DOCS / "corridas.csv", index=False)
    reent = corridas[corridas["tags.fase"] == "reentrenamiento"].dropna(axis=1, how="all")
    reent.to_csv(DOCS / "reentrenamientos.csv", index=False)
    print(f"docs/corridas.csv: {len(corridas)} corridas {corridas['tags.fase'].value_counts().to_dict()}")
    print(f"docs/reentrenamientos.csv: {len(reent)} corridas")

    client = mlflow.MlflowClient()
    aliases = client.get_registered_model(NOMBRE_MODELO).aliases
    filas = []
    for v in sorted(client.search_model_versions(f"name = '{NOMBRE_MODELO}'"), key=lambda v: int(v.version)):
        filas.append({"version": int(v.version), "alias": ",".join(a for a, n in aliases.items() if n == v.version),
                      "run_id": v.run_id, "creada": pd.to_datetime(v.creation_timestamp, unit="ms", utc=True),
                      **{f"tag_{k}": t for k, t in sorted(v.tags.items())}})
    versiones = pd.DataFrame(filas)
    versiones.to_csv(DOCS / "versiones_modelo.csv", index=False)
    print(f"docs/versiones_modelo.csv: {len(versiones)} versiones; alias {aliases}")


if __name__ == "__main__":
    main()
