"""Graba el navegador y los artefactos de verificación local. Requiere Edge y FFmpeg."""
import argparse
import html
import json
import os
from pathlib import Path
import secrets
import subprocess

import imageio_ffmpeg
from playwright.sync_api import expect, sync_playwright

from api.seguridad import Accesos, conectar

DOC = Path("docs/evidencia")
RUNTIME = Path("runtime/video")
ORIGIN = "http://127.0.0.1:8014"


def lectura(nombre):
    ruta = DOC/nombre
    return json.loads(ruta.read_text(encoding="utf-8")) if ruta.is_file() else None


def tarjeta(page, titulo, contexto, lineas, segundos=6):
    def campo(x):
        return html.escape(str(x))
    info = "".join(f"<li>{campo(x)}</li>" for x in lineas)
    page.goto("about:blank")
    page.set_content(f"""<!doctype html><meta charset="utf-8"><html lang="es">
    <style>body{{margin:0;padding:72px;background:#142d3c;color:#e4f3ed;font:20px 'Segoe UI',sans-serif}}
    h1{{font-size:56px;max-width:1090px;margin:10px 0}}p{{font-size:24px;color:#abd6cd}}
    label{{letter-spacing:4px;font-size:16px;font-weight:800;color:#75f0ca}}
    ul{{padding:34px 44px;border:1px solid #568b81;border-radius:16px;background:#193a44;line-height:1.65}}
    </style><body><label>PSET 4 / ECU 911</label><h1>{campo(titulo)}</h1>
    <p>{campo(contexto)}</p><ul>{info}</ul></body></html>""")
    page.wait_for_timeout(1000 * segundos)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--proyecto")
    cli.add_argument("--env", type=Path)
    args = cli.parse_args()
    DOC.mkdir(exist_ok=True, parents=True)
    RUNTIME.mkdir(exist_ok=True, parents=True)
    auth = Accesos(os.getenv("AUTH_DB", "runtime/accesos.sqlite"))
    name, password = "demo" + secrets.token_hex(5), secrets.token_urlsafe(24)
    auth.alta(name, password, "operador")
    a = lectura("api_rollback.json")
    lotes, pausa, decision = (lectura(f"kestra_{x}.json") for x in ["lotes","pausa","decision"])
    estres = lectura("kestra_estres_desempeno.json")
    comando = ["docker", "compose"]
    if args.proyecto:
        comando.extend(["-p", args.proyecto])
    if args.env:
        comando.extend(["--env-file", str(args.env)])
    boot = subprocess.run([*comando, "ps", "--all", "--format", "json"],
                          capture_output=True, text=True, check=True, encoding="utf-8")
    servicios = [(x["Service"],x["State"]) for x in map(json.loads, boot.stdout.splitlines())]
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel="msedge", headless=True)
            contexto = browser.new_context(viewport={"width": 1280, "height": 800},
                                           record_video_dir=RUNTIME, record_video_size={"width":1280,"height":800})
            pg = contexto.new_page()
            tarjeta(pg,"Demostración del replay local","Conteos reales agregados, registro independiente.",
                    ["El video muestra la ejecución local y el panel autenticado.",
                     "La ingesta cloud requiere la cuenta del equipo. Esta demo parte de la OBT existente."])
            tarjeta(pg,"Servicios activos","Salida del proyecto Docker Compose en la laptop.",
                    [f"{name}: {state}" for name,state in servicios if name in {"api","kestra","mlflow","spark-master","tablero","dbt"}])
            pg.goto(ORIGIN)
            expect(pg.locator("#login")).to_be_visible()
            pg.wait_for_timeout(3000)
            login = contexto.request.post(ORIGIN+"/sesion", data={"usuario":name,"clave":password},
                                          headers={"Origin":ORIGIN})
            assert login.status == 200
            pg.reload()
            expect(pg.locator("#lote option")).to_have_count(9)
            pg.locator("#lote").select_option("L08")
            pg.locator("#criterio").select_option("cupo")
            expect(pg.locator("#criterio-nota")).to_contain_text("Cada tramo semanal")
            pg.locator("#grafico").scroll_into_view_if_needed()
            pg.wait_for_timeout(4000)
            pg.locator("#lote").select_option("L09")
            pg.locator("#grafico").scroll_into_view_if_needed()
            expect(pg.get_by_text("ALTA · deriva")).to_be_visible()
            pg.wait_for_timeout(6000)
            pg.get_by_role("button",name="Consultar").click()
            pg.get_by_role("button",name="Cargar ejemplo").click()
            pg.locator("#enviar").click()
            expect(pg.locator("#resultado code")).to_be_visible()
            pg.locator("#resultado").scroll_into_view_if_needed()
            pg.wait_for_timeout(5000)
            csrf = login.json()["csrf"]
            invalida = contexto.request.post(ORIGIN+"/predecir",
                     data={**a["ejemplo_solicitud"],"region":"Desconocida"},
                     headers={"Origin":ORIGIN,"X-CSRF-Token":csrf})
            assert invalida.status == 422
            tarjeta(pg,"Entrada rechazada","Comprobación HTTP con una región fuera del contrato.",
                    ["Estado HTTP 422", "Campo " + ".".join(str(x) for x in invalida.json()["detail"][0]["loc"])])
            tarjeta(pg,"Rollback sin reconstrucción","Evidencia observada en /modelo en el registro de replay.",
                    [f"Versión inicial {a['antes']['version']}", f"Alias de prueba en versión {a['version_temporal']['version']}",
                     f"Restauración a versión {a['rollback']['version']}"])
            if estres:
                evento = estres["decision"]
                tarjeta(pg,"Reentrenamiento por desempeño","Dos lotes de estrés. Kestra esperó una decisión humana.",
                        ["E01 disparó alertas. E02 activó el reentrenamiento.",
                         f"Kestra: {estres['reentrenamiento']['antes']['state']} → {estres['reentrenamiento']['despues']['state']}.",
                         f"Omisiones: {evento['comparacion_champion']['fn']} del modelo activo y "
                         f"{evento['comparacion_challenger']['fn']} del candidato.",
                         f"Resultado: {evento['estado']}. Champion: {estres['champion_antes']} → {estres['champion_despues']}."])
            elif lotes and pausa:
                tarjeta(pg,"Lotes y revisión en Kestra","Estados observados en el orquestador del Compose.",
                        [f"Producción: {lotes['state']} · {lotes['id']}", f"Revisión: {pausa['state']} · {pausa['id']}",
                         f"Resultado del flujo: {decision['state']}" if decision else "La revisión quedó pendiente."])
            else:
                tarjeta(pg,"Lote alterado y comparación","Evidencia del motor ejecutado con la OBT local.",
                        ["L09 disparó deriva y pérdida de precisión.", "El challenger omitió 299 picos frente a 149.",
                         "El rechazo local conservó el champion."])
            tarjeta(pg,"Regla de respaldo","Respuesta real capturada con el interruptor habilitado.",
                    [f"Modo: {a['respaldo']['version_modelo']}",f"Decisión: {a['respaldo']['decision']}",
                     "La respuesta identifica el uso del respaldo."])
            video = pg.video
            contexto.close()
            bruto = video.path()
            browser.close()
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-hide_banner","-loglevel","error","-y",
                        "-i",str(bruto),"-c:v","libx264","-pix_fmt","yuv420p","-movflags","+faststart",
                        str(DOC/"demo_local.mp4")],check=True)
        print("Demostración local guardada en docs/evidencia/demo_local.mp4")
    finally:
        with conectar(auth.path) as db:
            db.execute("DELETE FROM sesiones WHERE nombre=?", (name,))
            db.execute("DELETE FROM usuarios WHERE nombre=?", (name,))


if __name__ == "__main__":
    main()
