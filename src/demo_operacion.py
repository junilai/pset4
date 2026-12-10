"""
Demostración de rollback y del interruptor de respaldo contra la API en ejecución (PSet 4, secciones 4 y 8).

  1. Estado inicial: champion = v2 sirviendo.
  2. Promoción equivocada (simulada): se mueve el alias champion a una versión rechazada (v4 por defecto)
     y se espera a que la API la tome sola (recarga del alias cada MODELO_TTL_SEG, sin reconstruir la imagen).
  3. Rollback con `src.reentrenar.rollback()`: champion vuelve a la versión del alias `anterior`.
  4. Interruptor de respaldo: POST /admin/respaldo activar=true -> la API responde con la regla estacional;
     activar=false -> vuelve al modelo.

Las predicciones de la demo se registran con lote = 0 para separarlas de la simulación.
Escribe la evidencia en docs/demo_operacion.md.

Uso:  python -m src.demo_operacion [--version-erronea 4]
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from datetime import datetime, timezone

import httpx

from src.datos import RAIZ, _cargar_env
from src.pipeline import NOMBRE_MODELO, configurar_mlflow
from src.reentrenar import rollback

warnings.filterwarnings("ignore")
EJEMPLO = json.loads((RAIZ / "tests" / "ejemplo_solicitud.json").read_text(encoding="utf-8"))


def _ahora() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Demo:
    def __init__(self, url: str, token: str):
        self.http = httpx.Client(base_url=url, timeout=30)
        self.token = token
        self.filas: list[dict] = []

    def registrar(self, paso: str, accion: str, **resultado):
        fila = {"ts_utc": _ahora(), "paso": paso, "accion": accion, **resultado}
        self.filas.append(fila)
        print(json.dumps(fila, ensure_ascii=False))

    def modelo(self) -> dict:
        return self.http.get("/modelo").json()

    def predecir(self) -> dict:
        r = self.http.post("/predecir", params={"lote": 0}, json=EJEMPLO)
        r.raise_for_status()
        return r.json()

    def esperar_version(self, version: int, limite_seg: int = 90) -> float:
        t0 = time.time()
        while time.time() - t0 < limite_seg:
            if self.modelo().get("version") == version:
                return time.time() - t0
            time.sleep(2)
        raise TimeoutError(f"La API no tomó la v{version} en {limite_seg} s")

    def respaldo(self, activar: bool) -> int:
        r = self.http.post("/admin/respaldo", json={"activar": activar}, headers={"X-Admin-Token": self.token})
        return r.status_code


def _resumen_pred(p: dict) -> dict:
    return {"version_modelo": p["version_modelo"], "alias": p["alias"], "respaldo": p["respaldo"],
            "motivo_respaldo": p["motivo_respaldo"], "probabilidad": round(p["probabilidad"], 4),
            "umbral": p["umbral"], "decision": p["decision"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version-erronea", type=int, default=4)
    a = ap.parse_args()
    _cargar_env()
    client = configurar_mlflow().MlflowClient()
    demo = Demo(os.environ.get("API_URL", "http://localhost:8000"), os.environ["ADMIN_TOKEN"])

    inicial = int(client.get_model_version_by_alias(NOMBRE_MODELO, "champion").version)
    demo.registrar("1", "Estado inicial", modelo_api=demo.modelo()["version"], **_resumen_pred(demo.predecir()))

    # 2. promoción equivocada simulada
    client.set_registered_model_alias(NOMBRE_MODELO, "anterior", str(inicial))
    client.set_registered_model_alias(NOMBRE_MODELO, "champion", str(a.version_erronea))
    client.set_model_version_tag(NOMBRE_MODELO, str(a.version_erronea), "demo_promocion_erronea", _ahora())
    seg = demo.esperar_version(a.version_erronea)
    demo.registrar("2", f"Promoción equivocada simulada: alias champion -> v{a.version_erronea} (versión rechazada)",
                   segundos_hasta_que_la_api_la_toma=round(seg, 1), **_resumen_pred(demo.predecir()))

    # 3. rollback
    rollback(None)
    seg = demo.esperar_version(inicial)
    demo.registrar("3", f"Rollback: python -m src.reentrenar rollback -> champion = alias anterior (v{inicial})",
                   segundos_hasta_que_la_api_la_toma=round(seg, 1), **_resumen_pred(demo.predecir()))
    # el alias anterior quedó en la versión rechazada: se quita para que un rollback futuro no la reactive
    client.delete_registered_model_alias(NOMBRE_MODELO, "anterior")

    # 4. interruptor de respaldo
    sin_token = demo.http.post("/admin/respaldo", json={"activar": True}).status_code
    demo.registrar("4a", "POST /admin/respaldo sin X-Admin-Token", codigo_http=sin_token)
    demo.registrar("4b", "POST /admin/respaldo activar=true", codigo_http=demo.respaldo(True),
                   salud=demo.http.get("/salud").json()["estado"], **_resumen_pred(demo.predecir()))
    demo.registrar("4c", "POST /admin/respaldo activar=false", codigo_http=demo.respaldo(False),
                   salud=demo.http.get("/salud").json()["estado"], **_resumen_pred(demo.predecir()))
    demo.http.post("/admin/vaciar", headers={"X-Admin-Token": demo.token})

    final = client.get_registered_model(NOMBRE_MODELO).aliases
    lineas = ["# Demostración de rollback e interruptor de respaldo", "",
              f"Generado por `python -m src.demo_operacion` el {_ahora()} contra la API del docker-compose "
              f"(modelo `models:/{NOMBRE_MODELO}@champion`, recarga del alias cada `MODELO_TTL_SEG` = 30 s).",
              "Las predicciones de la demo quedan en `ML.PREDICCIONES` con `LOTE = 0`.", "",
              "| Paso | Hora (UTC) | Acción | Resultado |", "|---|---|---|---|"]
    for f in demo.filas:
        res = ", ".join(f"{k} = {v}" for k, v in f.items() if k not in ("ts_utc", "paso", "accion"))
        lineas.append(f"| {f['paso']} | {f['ts_utc'][11:19]} | {f['accion']} | {res} |")
    lineas += ["", f"Alias al terminar: `{final}`. Ningún paso necesitó reconstruir ni reiniciar la imagen."]
    (RAIZ / "docs" / "demo_operacion.md").write_text("\n".join(lineas) + "\n", encoding="utf-8")
    print("docs/demo_operacion.md escrito; alias finales:", final)


if __name__ == "__main__":
    main()
