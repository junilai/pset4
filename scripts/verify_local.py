"""Comprueba rollback y respaldo sobre un registro local de pruebas."""
import json
import os
from pathlib import Path
import secrets
import tempfile

from fastapi.testclient import TestClient
import mlflow
import pandas as pd

from api.main import crear_api
from api.registro import Registro
from api.seguridad import Accesos
from src.almacen import Almacen
from src.politica import MODELO


def main():
    assert os.environ["MLFLOW_TRACKING_URI"].startswith("sqlite:///runtime/"), "Usa solo el registro de replay"
    uri = os.environ["MLFLOW_TRACKING_URI"]
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    reg = Registro(uri, 0)
    client = reg.client()
    original = client.get_model_version_by_alias(MODELO, "champion")
    alterna = client.get_model_version_by_alias(MODELO, "challenger")
    assert client.get_run(original.run_id).data.tags.get("entorno") == "replay_local"
    assert client.get_run(alterna.run_id).data.tags.get("entorno") == "reentrenamiento"
    perfil = json.loads(Path("data/perfil.json").read_text(encoding="utf-8"))
    prueba = pd.read_csv("tests/fixtures/muestra.csv", dtype={"cod_canton": str}).drop(columns="target").iloc[0].to_dict()
    key = secrets.token_urlsafe(22)
    origen = "http://127.0.0.1:8000"
    with tempfile.TemporaryDirectory(dir="runtime", prefix="comprobacion-") as tmp:
        ruta = Path(tmp)
        auth = Accesos(ruta / "auth.sqlite")
        auth.alta("validador", key, "operador")
        db = Almacen(ruta / "op.sqlite")
        with TestClient(crear_api(registro=reg, almacen=db, accesos=auth, perfil=perfil), base_url=origen) as api:
            login = api.post("/sesion", json={"usuario": "validador", "clave": key}, headers={"Origin": origen})
            login.raise_for_status()
            headers = {"Origin": origen, "X-CSRF-Token": login.json()["csrf"]}
            antes = api.get("/modelo").json()
            prediccion = api.post("/predecir", headers=headers, json=prueba)
            invalida = api.post("/predecir", headers=headers, json={**prueba, "region": "Desconocida"})
            assert prediccion.status_code == 200 and invalida.status_code == 422
            try:
                client.set_registered_model_alias(MODELO, "champion", alterna.version)
                despues = api.get("/modelo").json()
                assert despues["version"] == str(alterna.version)
            finally:
                client.set_registered_model_alias(MODELO, "champion", original.version)
            rollback = api.get("/modelo").json()
            assert rollback["version"] == str(original.version)
            os.environ["FORZAR_RESPALDO"] = "1"
            try:
                fallback = api.post("/predecir", headers=headers, json=prueba).json()
                assert fallback["respaldo"] and fallback["motivo_respaldo"] == "interruptor_respaldo"
            finally:
                os.environ.pop("FORZAR_RESPALDO")
    evidence = {"entorno": "registro_clonado_para_replay", "imagen_reconstruida": False,
                "antes": antes, "version_temporal": despues, "rollback": rollback,
                "ejemplo_solicitud": prueba, "valida": prediccion.json(),
                "invalida": {"status": invalida.status_code, **invalida.json()}, "respaldo": fallback}
    Path("docs/evidencia").mkdir(parents=True, exist_ok=True)
    Path("docs/evidencia/api_rollback.json").write_text(json.dumps(evidence, indent=2, ensure_ascii=False),
                                                       encoding="utf-8")
    print(f"HTTP {prediccion.status_code}/{invalida.status_code}, versiones {antes['version']} a "
          f"{despues['version']} a {rollback['version']}, respaldo {fallback['decision']}")


if __name__ == "__main__":
    main()
