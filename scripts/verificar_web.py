"""Prueba el flujo de usuario en Edge/Chromium. Captura evidencia sin credenciales."""
import argparse
import json
import os
from pathlib import Path
import secrets

from playwright.sync_api import expect, sync_playwright

from api.seguridad import Accesos, conectar

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--lote", default="L09")
    parser.add_argument("--cantidad", type=int, default=9)
    parser.add_argument("--destino", type=Path, default=Path("docs/evidencia"))
    args = parser.parse_args()
    if args.url not in {"http://127.0.0.1:8000", "http://127.0.0.1:8014"}:
        parser.error("Ejecutar solamente sobre la instancia local")
    auth = Accesos(os.getenv("AUTH_DB", "runtime/accesos.sqlite"))
    name = "demo" + secrets.token_hex(5)
    password = secrets.token_urlsafe(23)
    auth.alta(name, password, "operador")
    out = args.destino
    out.mkdir(parents=True, exist_ok=True)
    errores = []
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="msedge", headless=True)
            context = browser.new_context(viewport={"width": 1440, "height": 1020}, reduced_motion="reduce")
            page = context.new_page()
            page.on("pageerror", lambda e: errores.append(str(e)))
            page.goto(args.url)
            expect(page.get_by_role("heading", name="Iniciar sesión")).to_be_visible()
            page.screenshot(path=out/"01_acceso.png")
            page.locator("#usuario").fill(name)
            page.locator("#clave").fill(password)
            page.get_by_role("button", name="Entrar al tablero").click()
            expect(page.locator("#lote option")).to_have_count(args.cantidad)
            page.locator("#lote").select_option(args.lote)
            expect(page.get_by_text("Etiquetas disponibles para todo el lote.")).to_be_visible()
            expect(page.get_by_text("ALTA · deriva")).to_be_visible()
            page.locator("#criterio").select_option("cupo")
            expect(page.locator("#criterio-nota")).to_contain_text("Cada tramo semanal")
            expect(page.get_by_text("Proporción de picos", exact=True)).to_be_visible()
            expect(page.get_by_role("columnheader", name="Omisiones a cupo igual")).to_be_visible()
            page.screenshot(path=out/"02_monitoreo.png")
            page.get_by_role("button", name="Consultar").click()
            page.get_by_role("button", name="Cargar ejemplo").click()
            expect(page.locator("#campo_dow_obj")).to_have_value("1")
            page.locator("#enviar").click()
            expect(page.locator("#resultado code")).to_be_visible()
            page.screenshot(path=out/"03_consulta.png", full_page=True)
            page.get_by_role("button", name="Guía rápida").click()
            page.get_by_text("Investiga una alerta antes de actuar").click()
            expect(page.get_by_text("Una alerta de deriva indica", exact=False)).to_be_visible()
            page.set_viewport_size({"width": 390, "height": 844})
            assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
            page.screenshot(path=out/"04_guia_movil.png", full_page=True)
            page.get_by_role("button", name="Cerrar sesión").click()
            expect(page.get_by_role("heading", name="Iniciar sesión")).to_be_visible()
            assert context.request.get(args.url + "/tablero").status == 401
            browser.close()
    finally:
        with conectar(auth.path) as db:
            db.execute("DELETE FROM sesiones WHERE nombre=?", (name,))
            db.execute("DELETE FROM usuarios WHERE nombre=?", (name,))
    assert not errores, errores
    evidence = {"motor": "Microsoft Edge / Playwright", "errores_javascript": errores,
                "acciones": ["iniciar_sesion", f"seleccionar_{args.lote}", "comparar_cupo", "predecir",
                             "guia_movil", "cerrar_sesion"],
                "acceso_sin_sesion": 401}
    (out/"web.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print("Flujo de navegador validado en escritorio y móvil.")


if __name__ == "__main__":
    main()
