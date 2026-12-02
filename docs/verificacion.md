# Verificación y evidencia

El PSet usa la OBT que el equipo preparó localmente con el proceso de PSet 2. El registro del compañero y sus credenciales de Snowflake se mantienen fuera de esta copia. La réplica usa el contrato, estimador, configuración y umbral del PSet 3 compartido, con un identificador de ejecución independiente.

| Requisito | Evidencia local | Validación adicional del equipo |
|---|---|---|
| Despliegue batch, contrato y trazabilidad | `api/`, `docker-compose.yml`, `docs/evidencia/api_rollback.json`. HTTP 200/422 con modelo, ID y fila persistida. | Prueba con el registro original y archivo de snapshot correspondiente. |
| API y plataforma | Login, roles, revocación, CSRF, tamaño del cuerpo, bloqueo de origen, guía y flujo comprobado en Edge de escritorio y móvil. | Aprobar el entorno de acceso compartido y HTTPS antes de exponerlo. |
| Tests y CI/CD | Suite de 73 pruebas, incluida la priorización de picos y la equivalencia entre consulta individual y lote. Imagen local construida. CI prueba push y PR y publica una imagen de revisión en `juandi`. | La publicación de producción corre cuando CI esté en verde en `main`. |
| Registro y rollback | MLflow local. Secuencia 1 → 3 → 1 por alias. `api_rollback.json` guarda las respuestas. La versión usada por cada inferencia consta en `predicciones.csv`. | Ensayo equivalente con las versiones del registro exacto del equipo antes del despliegue. |
| Datos end-to-end | Ingesta, dbt y Spark integrados. Docker arrancó los servicios y Kestra importó 12 flujos. Referencias históricas de PSet 2 en anexos. | Ejecutar ingesta, dbt build, Spark OBT y comprobar tablas con una cuenta autorizada de Snowflake. |
| Simulación temporal | Nueve períodos, 39.872 predicciones; los ocho lotes naturales tuvieron cero alertas. Se verificó la conciliación al madurar t+3. `kestra_lotes.json` documenta producción desde Kestra. | Comprobar las tablas remotas y la carga idempotente en Snowflake. |
| Monitoreo | PSI, KS y chi cuadrado por variable, cantidad de alertas, calidad y métricas por ventana. L09 activó deriva y deterioro de precisión. | Definir capacidad operativa con el patrocinador y validar en un período no repetido. |
| Reentrenamiento | Alias, comparación pareada, pausa y rechazo del challenger en replay. Ver `reentrenamientos.csv`, corridas MLflow y evidencia de Kestra. | Practicar aprobación manual con el responsable y una ejecución aislada antes del piloto. |
| Ética y negocio | Resultados regionales en `subgrupos_naturales.csv`. En lotes naturales, 12,4% menos omisiones y 938 falsas alarmas adicionales. | Acordar presupuesto de avisos y criterios de cobertura regional. |
| Entrega | Memo de 10 páginas, 11 diapositivas, anexos y demo local. Los notebooks 06 de simulación y 07 se ejecutaron desde kernels nuevos. Las salidas analíticas heredadas identifican el PSet 3 original. | Adjuntar evidencia de ingesta cloud y las observaciones del docente al disponer de ellas. |

Referencias de implementación de los laboratorios: Semana 12 (FastAPI, contrato y respuestas 422), Semana 13 (alias de MLflow, monitoreo y promoción) y Semana 15 (presupuesto operativo, evaluación por subgrupo y criterios de retirada).

El protocolo de 1e-6 compara el PR-AUC de la fixture con su run. Los informes separan el resultado de PSet 3, la réplica de PSet 4 y L09. Los 4xx y 5xx se miden sobre solicitudes observadas y se reportan vacíos en períodos sin tráfico HTTP. La latencia histórica por fila es amortizada en ejecución batch.

El replay de Docker y Kestra también produjo 39.872 predicciones etiquetadas, registró dos alertas en L09 y rechazó su versión candidata 2. El alias quedó en versión 1 del registro de Docker (run `caba3ffa94824053a81e9b68dfeef941`). Los números de versión de ese registro son independientes del registro local de SQLite que generó los CSV.

Construcción de imagen y pytest verificados en [GitHub Actions para juandi](https://github.com/junilai/pset4/actions/runs/46774676239/job/143096942085). La revisión de dependencias en la imagen API probó pip 26.3 y Pillow 13.0.0 con `pip-audit`. La base consultada no devolvió avisos conocidos para los paquetes Python de esa comprobación. Este alcance no cubre el sistema anfitrión ni servicios externos.
