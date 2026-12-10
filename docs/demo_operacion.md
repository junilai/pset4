# Demostración de rollback e interruptor de respaldo

Generado por `python -m src.demo_operacion` el 2026-12-10T17:35:24+00:00 contra la API del docker-compose (modelo `models:/ecu911-modelo@champion`, recarga del alias cada `MODELO_TTL_SEG` = 30 s).
Las predicciones de la demo quedan en `ML.PREDICCIONES` con `LOTE = 0`.

| Paso | Hora (UTC) | Acción | Resultado |
|---|---|---|---|
| 1 | 17:34:42 | Estado inicial | modelo_api = 2, version_modelo = 2, alias = champion, respaldo = False, motivo_respaldo = None, probabilidad = 0.0418, umbral = 0.14500000000000002, decision = operacion_normal |
| 2 | 17:34:44 | Promoción equivocada simulada: alias champion -> v4 (versión rechazada) | segundos_hasta_que_la_api_la_toma = 2.0, version_modelo = 4, alias = champion, respaldo = False, motivo_respaldo = None, probabilidad = 0.0378, umbral = 0.14500000000000002, decision = operacion_normal |
| 3 | 17:35:17 | Rollback: python -m src.reentrenar rollback -> champion = alias anterior (v2) | segundos_hasta_que_la_api_la_toma = 32.1, version_modelo = 2, alias = champion, respaldo = False, motivo_respaldo = None, probabilidad = 0.0418, umbral = 0.14500000000000002, decision = operacion_normal |
| 4a | 17:35:17 | POST /admin/respaldo sin X-Admin-Token | codigo_http = 401 |
| 4b | 17:35:17 | POST /admin/respaldo activar=true | codigo_http = 200, salud = degradado, version_modelo = None, alias = None, respaldo = True, motivo_respaldo = interruptor_activado, probabilidad = 0.4603, umbral = 0.5, decision = operacion_normal |
| 4c | 17:35:17 | POST /admin/respaldo activar=false | codigo_http = 200, salud = ok, version_modelo = 2, alias = champion, respaldo = False, motivo_respaldo = None, probabilidad = 0.0418, umbral = 0.14500000000000002, decision = operacion_normal |

Alias al terminar: `{'champion': '2'}`. Ningún paso necesitó reconstruir ni reiniciar la imagen.
