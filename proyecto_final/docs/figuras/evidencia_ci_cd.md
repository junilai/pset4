# Evidencia de CI/CD (texto)

Evidencia en texto de las corridas de GitHub Actions. El equipo puede agregar capturas
reales de pantalla de estas corridas en esta carpeta para el memo.

## CI (push a la rama `jarod`)
- Corrida: https://github.com/junilai/pset4/actions/runs/46764430319 (id 46764430319)
- Commit: 3757e5224fbce132273a31d8a23836a59c8679a0
- Conclusion: success (jobs `pruebas` y `imagen-api`, ambos success)
- Pruebas con `REGISTRO=archivo` e instalacion solo de `requirements-ci.txt` (sin torch/timesfm).

## CD (push del tag `api-v1.0.0`)
- Corrida: https://github.com/junilai/pset4/actions/runs/46764661890 (id 46764661890)
- Conclusion: success (`ci / pruebas`, `ci / imagen-api`, `publicar`)
- Imagen: `ghcr.io/junilai/pset4-api:3757e5224fbce132273a31d8a23836a59c8679a0`
  y `ghcr.io/junilai/pset4-api:api-v1.0.0`
- Digest publicado (log del paso "Construir y publicar"):
  `sha256:93e0c916c74a5106ccc12a170deab716379d5f846ac3b5a7e04b1b26d8957321`
- Nota: `docker manifest inspect` desde la maquina local fallo con EOF al pedir blobs a ghcr.io
  (el paquete es privado y no hay sesion de docker en ghcr.io); la publicacion se verifica por el log.
