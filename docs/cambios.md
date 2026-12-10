# Cambios y decisiones del PSet final

| Decisión o asunto verificado | Cambio o evidencia | Archivo |
|---|---|---|
| PSet 1. Planificación t+3 y t+7, alerta para revisión y meta de reducir 10% de omisiones | t+3 sirve en el portal. Se verifica el modelo t+7 del equipo para planificación semanal sobre la misma ventana de decisión. | `src/politica.py`, `docs/mejoras.md` |
| PSet 1. Umbral inicial de 0,70 | Se mantiene el umbral empírico de PSet 3 (0,14057) para el replay. El umbral de un nuevo challenger se calibra dentro del entrenamiento. | `src/politica.py`, `src/reentrenar.py` |
| PSet 2. Cobertura de calendario, sin cantón asignable y límites de Sevilla Don Bosco | Conservamos el snapshot con grano cantón-día, spine, exclusión trazada y reasignación ya corregida. Se recuperaron los componentes de ingesta y las validaciones. | `dbt/`, `spark/`, `docs/modelo_dimensional.md` |
| PSet 3. Evitar fuga por features y por calendario | Ingerimos predictores sin leer campos de target en la fase de generación. La verificación une exclusivamente después de t+3 con el P90 de referencia. | `src/datos.py`, `src/simulacion.py`, `src/snow.py` |
| PSet 3. Identidad del modelo compartido | Se utiliza el contrato y configuración de `main` (commit 901e96a). La réplica local usa OBT local real y un run diferente, con SHA completo. | `src/preparar.py`, `tests/fixtures/metrica.json` |
| Carga operativa de alertas | Se añade guardarraíl de precisión del 20%, reportes regionales y comparación de falsas alarmas. El 20% es un supuesto operativo a consensuar, no una medición de capacidad. | `monitoreo/alertas.py`, `src/reentrenar.py` |
| Política de producción | La regla estacional es el respaldo, el modelo se mueve mediante alias administrados y una nueva versión no pasa al servicio sin comparación y revisión. | `api/registro.py`, `kestra/flows/reentrenamiento.yml` |
| Pitch PSet 1 | Las diapositivas del PSet 4 usan los resultados observados del replay natural y muestran carga extra y límites de extrapolación. | `docs/monitoreo.csv`, presentación PSet 4 |
| Resultado de negocio y capacidad | Se incorpora la evaluación con el cupo semanal de la regla y resultados por región y cuartil de volumen. Los resultados con umbral operativo se reportan junto con la carga que generan. | `docs/presupuesto_semanal.csv`, `docs/evidencia/comparacion_campeones_subgrupos.csv` |
| Evidencia de reentrenamiento | Además del diagnóstico L09, dos lotes aislados demuestran el disparador por desempeño, la pausa y la decisión de conservar el champion. | `kestra/flows/produccion_estres.yml`, `docs/evidencia/kestra_estres_desempeno.json` |

Las observaciones personales de calificación de los tres PSets anteriores no estaban disponibles en la carpeta. El registro distingue las decisiones y limitaciones verificables en los memos de cualquier comentario del profesor que el equipo deba incorporar.
