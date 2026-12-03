# Procedencia de la evidencia

Los agregados de los 36 lotes de marzo a octubre, las 109.760 predicciones y las ocho decisiones históricas vienen de la simulación del equipo. Se preservan los identificadores originales del PSet 3 y los resultados que sustentan el memo. La imagen publicada se comprobó en el registro del flujo de CD. [GitHub Actions](https://github.com/junilai/pset4/actions/runs/46764661890)

La verificación local usó una copia de la OBT y las dos fixtures del PSet 3, registradas con sus corridas de origen en [corridas_local.csv](corridas_local.csv). El [CSV individual](../predicciones.csv) contiene la exportación del registro de esa réplica para L12, L13, L20, L21 y L22, junto con las consultas de demostración. En L22 se conservan las predicciones de ambos intentos. Snowflake registró la inferencia, y el almacenamiento del mapa de envíos falló por un desfase de reloj durante la carga en el stage. El resumen histórico sigue siendo la fuente de las cifras de negocio.

Los CSV con sufijo `_local` identifican las corridas y eventos de esa verificación. El lote L20 emitió alertas altas a 3 y 7 días. La revisión manual posterior usó L21 ya etiquetado para comparar las versiones, llegó a la pausa y rechazó el candidato. El cambio temporal de alias en la demostración de rollback se hizo en el registro aislado y se revirtió. [Video](demo_pset4.mp4)

Se ejecutaron de nuevo los notebooks 01, 02, 06 y 07. Los notebooks 03, 04, 05 y la reproducción del registro original conservan las salidas históricas del equipo. La retroalimentación de los PSets 1 y 2 está incorporada. Queda por recibir la del PSet 3. [Registro de cambios](../cambios.md)
