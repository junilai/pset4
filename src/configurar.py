"""Crea .env local con secretos únicos y sin credenciales externas."""
from pathlib import Path
import secrets


def main():
    ruta = Path(".env")
    if ruta.exists():
        raise SystemExit(".env ya existe. Se conserva el archivo actual.")
    variables = ("KESTRA_DB_PASSWORD", "MLFLOW_DB_PASSWORD", "WORKER_TOKEN",
                 "APPROVAL_TOKEN", "METRICS_TOKEN", "KESTRA_ADMIN_PASSWORD")
    generadas = {v: (("Aa1-" if v == "KESTRA_ADMIN_PASSWORD" else "") + secrets.token_urlsafe(32))
                 for v in variables}
    contenido = Path(".env.example").read_text(encoding="utf-8")
    with ruta.open("x", encoding="utf-8") as salida:
        for linea in contenido.splitlines():
            nombre = linea.split("=", 1)[0]
            salida.write(f"{nombre}={generadas[nombre]}\n" if nombre in generadas else f"{linea}\n")
    print("Configuración local creada. Los secretos permanecen en .env.")


if __name__ == "__main__":
    main()
