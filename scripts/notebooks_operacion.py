"""Genera y ejecuta los dos notebooks de operación a partir de evidencia local."""
from pathlib import Path
import sys

import nbformat as nb
from nbclient import NotebookClient

CARPETA = Path("notebooks")
TAREAS = {
    "06_simulacion_produccion.ipynb": [
        ("md", "# Simulación cronológica de producción\n\nLa OBT local conserva el grano cantón-día. Los primeros ocho lotes son naturales y L09 invierte dentro del cantón tres señales históricas con un desplazamiento de 30%. Los targets se adjuntan tres días después del cierre del lote. Las fechas del replay y la fecha real de ejecución se conservan por separado."),
        ("code", 'import pandas as pd\nfrom pathlib import Path\nroot = Path.cwd()\nif not (root / "docs").is_dir():\n    root = root.parent\nm = pd.read_csv(root / "docs/monitoreo.csv").sort_values("desde")\np = pd.read_csv(root / "docs/predicciones.csv")\nassert m.filas.sum() == len(p) and p.id_prediccion.is_unique\nassert ((pd.to_datetime(p.fecha_objetivo) - pd.to_datetime(p.fecha)).dt.days == 3).all()\nassert (pd.to_datetime(p.target_observado_el) >= pd.to_datetime(p.fecha_objetivo)).all()\nm[["lote", "desde", "hasta", "madura", "filas", "inducido", "maduro", "version"]]'),
        ("code", 'p[["id_prediccion", "lote", "fecha", "fecha_objetivo", "probabilidad", "decision", "version_modelo", "run_id", "snapshot_sha256"]].head(3)'),
        ("md", "La fracción cuyo target llegó se mide explícitamente. Estas predicciones son retrospectivas y jamás generaron acciones reales de ECU 911."),
    ],
    "07_analisis_monitoreo.ipynb": [
        ("md", "# Monitoreo y resultado de negocio\n\nLa reducción de falsos negativos se divide por las omisiones de la regla estacional. Separamos el escenario natural del estrés inducido."),
        ("code", 'import json\nimport pandas as pd\nfrom pathlib import Path\nroot = Path.cwd()\nif not (root / "docs").is_dir():\n    root = root.parent\nm = pd.read_csv(root / "docs/monitoreo.csv").sort_values("desde")\na = pd.read_csv(root / "docs/alertas.csv")\nr = pd.read_csv(root / "docs/reentrenamientos.csv")\nassert set(a.lote) == {"L09"}\na[["lote","tipo","severidad","detalle","accion"]]'),
        ("code", 'cols = ["desempeno.fn_modelo", "desempeno.fn_baseline", "desempeno.fn_no_actuar", "desempeno.fp_modelo", "desempeno.fp_baseline"]\ns = m.loc[~m.inducido, cols].sum()\ndisplay(m[["lote","diagnostico",*cols]])\nprint(f"Reducción en lotes naturales: {1-s[cols[0]]/s[cols[1]]:.2%}")\nr[["lote", "champion_version", "challenger_version", "estado", "motivo_decision"]]'),
        ("code", 'from IPython.display import Image\ndisplay(Image(filename=str(root / "docs/negocio.png")))'),
        ("md", "## Comparación a igual cupo semanal\nEl cupo se fija con el número de avisos de la regla en cada semana ISO. El modelo selecciona por probabilidad antes de consultar el target. La tabla de ocho lotes naturales agrupa los tramos de semanas que cruzan límites de lote."),
        ("code", 'c = pd.read_csv(root / "docs/presupuesto_semanal.csv")\nnormal = c[c.escenario == "natural"]\nassert normal.comparable.all()\nnombres = ["filas", "alertas_regla", "fn_regla", "fn_modelo_cupo"]\ndisplay(normal[nombres].sum().to_frame("Total natural"))\nprint(f"Reducción a igual número de alertas: {1 - normal.fn_modelo_cupo.sum()/normal.fn_regla.sum():.2%}")'),
        ("md", "## Campeones originales y réplica\nLos modelos t+3 comparten etiquetas en esta ventana local. El t+7 usa su fecha objetivo. La proporción de picos ayuda a interpretar la PR-AUC. La evaluación segmentada usa volumen anterior al replay."),
        ("code", 'modelos = pd.read_csv(root / "docs/evidencia/comparacion_campeones.csv")\ndisplay(modelos[["horizonte", "modelo", "evaluadas", "pr_auc", "prevalencia", "fn_modelo_cupo", "fn_baseline"]])\nsegmentos = pd.read_csv(root / "docs/evidencia/comparacion_campeones_subgrupos.csv")\nsegmentos.loc[(segmentos.horizonte == 3) & (segmentos.modelo == "original_pset3"), ["dimension", "grupo", "cantones", "positivos", "prevalencia", "fn_modelo_cupo", "fn_baseline"]]'),
        ("md", "## Reentrenamiento por desempeño en Kestra\nEn una instancia aislada, el segundo lote con caída consecutiva habilitó el candidato. La pausa registra la intervención humana y protege el alias cuando el candidato queda por debajo del criterio."),
        ("code", 'e = json.loads((root / "docs/evidencia/kestra_estres_desempeno.json").read_text(encoding="utf-8"))\nassert [(x["lote"], x["disparar_reentreno"]) for x in e["lotes"]] == [("E01", False), ("E02", True)]\nassert e["reentrenamiento"]["inputs"]["motivo"] == "desempeno"\nassert e["reentrenamiento"]["antes"]["state"] == "PAUSED"\nassert e["reentrenamiento"]["despues"]["state"] == "SUCCESS"\nassert e["champion_antes"] == e["champion_despues"]\ndisplay(pd.DataFrame([{"lote": x["lote"], "precision": x["desempeno"]["precision"], "reentrena": x["disparar_reentreno"]} for x in e["lotes"]]))\nprint("Resultado:", e["decision"]["estado"])'),
        ("md", "El lote de estrés quedó con protección de revisión humana. El challenger se comparó sobre las mismas etiquetas y se rechazó cuando incumplió la meta de omisiones. Los gráficos y CSV se pueden regenerar con el replay local."),
    ],
}


def main():
    for filename, cells in TAREAS.items():
        notebook = nb.v4.new_notebook(
            cells=[nb.v4.new_markdown_cell(body) if kind == "md" else nb.v4.new_code_cell(body)
                   for kind, body in cells],
            metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        )
        notebook = NotebookClient(notebook, timeout=120, kernel_name="python3").execute()
        nb.write(notebook, CARPETA / filename)
        print(f"{filename}: ejecución guardada")


if __name__ == "__main__":
    main()
