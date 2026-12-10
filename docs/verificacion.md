# Verificación y evidencia

El PSet usa la OBT que el equipo preparó localmente con el proceso de PSet 2. El registro del compañero y sus credenciales de Snowflake se mantienen fuera de esta copia. La réplica usa el contrato, estimador, configuración y umbral del PSet 3 compartido, con un identificador de ejecución independiente.

| Requisito | Evidencia local | Validación adicional del equipo |
|---|---|---|
| Despliegue batch, contrato y trazabilidad | `api/`, `docker-compose.yml`, `docs/evidencia/api_rollback.json`. HTTP 200/422 con modelo, ID y fila persistida. El pipeline original t+3 pasa por el contrato en pruebas. | Prueba con el registro remoto autorizado y el snapshot exacto. |
| API y plataforma | Login, roles, revocación, CSRF, tamaño del cuerpo, bloqueo de origen, guía y flujo comprobado en Edge de escritorio y móvil. | Aprobar el entorno de acceso compartido y HTTPS antes de exponerlo. |
| Tests y CI/CD | Suite local ampliada a 85 pruebas. Reproduce los dos modelos originales, verifica permisos de promoción y prueba el reintento idempotente de la outbox. Imagen local construida. CI prueba push y PR y publica una imagen de revisión en `juandi`. | La publicación de producción corre cuando CI esté en verde en `main`. |
| Registro y rollback | MLflow local. Secuencia 1 → 3 → 1 por alias. `api_rollback.json` guarda las respuestas. La versión usada por cada inferencia consta en `predicciones.csv`. | Ensayo equivalente con las versiones del registro exacto del equipo antes del despliegue. |
| Datos end-to-end | Ingesta, dbt y Spark integrados. Docker arrancó los servicios y Kestra importó 12 flujos. Referencias históricas de PSet 2 en anexos. | Ejecutar ingesta, dbt build, Spark OBT y comprobar tablas con una cuenta autorizada de Snowflake. |
| Simulación temporal | Nueve períodos, 39.872 predicciones; los ocho lotes naturales tuvieron cero alertas. Se verificó la conciliación al madurar t+3. `kestra_lotes.json` documenta producción desde Kestra. | Comprobar las tablas remotas y la carga idempotente en Snowflake. |
| Monitoreo | PSI, KS y chi cuadrado por variable, calidad, prevalencia y métricas por ventana. El tablero identifica alertas y reentrenamientos. | Definir capacidad operativa con el patrocinador y validar en un período no repetido. |
| Reentrenamiento | E02 activó reentrenamiento por desempeño. Kestra pausó para revisión humana, se rechazó el challenger y el alias quedó en 1. Ver `docs/evidencia/kestra_estres_desempeno.json`. | Repetir el ejercicio con el perfil y registro remoto del equipo. |
| Ética y negocio | En lotes naturales, 12,4 % menos omisiones y 938 falsas alarmas adicionales con umbral operativo. Con cupo semanal igual, 0,80 % menos omisiones. El análisis ampliado desglosa región y volumen histórico. | Acordar presupuesto de avisos y criterios de cobertura regional. |
| Entrega | Memo de 10 páginas, 11 diapositivas, anexos y demo local. Los notebooks 06 de simulación y 07 se ejecutaron desde kernels nuevos. Las salidas analíticas heredadas identifican el PSet 3 original. | Adjuntar evidencia de ingesta cloud y las observaciones del docente al disponer de ellas. |

Referencias de implementación de los laboratorios: Semana 12 (FastAPI, contrato y respuestas 422), Semana 13 (alias de MLflow, monitoreo y promoción) y Semana 15 (presupuesto operativo, evaluación por subgrupo y criterios de retirada).

El protocolo de 1e-6 en Linux compara el PR-AUC de las muestras fijas con sus corridas. Los informes separan el resultado de PSet 3, la réplica de PSet 4 y los escenarios inducidos. Las tasas de error y los percentiles HTTP se reportan vacíos en períodos sin solicitudes. La latencia histórica por fila es amortizada en ejecución batch.

[Resultados de la comparación, prueba aislada y pendientes de entrega](mejoras.md).

El replay de Docker y Kestra también produjo 39.872 predicciones etiquetadas, registró dos alertas en L09 y rechazó su versión candidata 2. El alias quedó en versión 1 del registro de Docker (run `caba3ffa94824053a81e9b68dfeef941`). Los números de versión de ese registro son independientes del registro local de SQLite que generó los CSV.

Construcción de imagen y pytest verificados en [GitHub Actions para juandi](https://github.com/junilai/pset4/actions/runs/46774676239/job/143096942085). La revisión de dependencias en la imagen API probó pip 26.3 y Pillow 13.0.0 con `pip-audit`. La base consultada no devolvió avisos conocidos para los paquetes Python de esa comprobación. Este alcance no cubre el sistema anfitrión ni servicios externos.
