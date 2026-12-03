# Procedencia de la evidencia

## Corrida de entrega L12–L23

En la cuenta utilizada para la entrega, Kestra procesó 12 lotes semanales consecutivos con 37.632 predicciones distintas, 1.568 por lote y horizonte. Todos los lotes usaron los campeones registrados al volver a ejecutar los notebooks 03–05 del PSet 3. Los CSV de `docs/` corresponden a esta ejecución y a su experimento de MLflow. [Detalle individual](../predicciones.csv) · [Resumen por lote](../predicciones_resumen.csv) · [Corridas](../corridas.csv)

| Horizonte | Versión | Run de MLflow | Predicciones | Respaldo |
|---|---:|---|---:|---:|
| t+3 | 3 | `45820962df5c49ff97323c6ca1159656` | 18.816 | 0 |
| t+7 | 2 | `b6ca6f95c96248d69037ac2f7c2d9658` | 18.816 | 0 |

Las etiquetas están completas para L12–L22. Frente a la regla, el modelo anticipó 120 picos adicionales a t+3 (11,85 % menos omisiones) y 70 a t+7 (7,03 % menos). Generó 478 y 246 alertas adicionales respectivamente. A igual número de alertas, se evitaron 16 y 13 omisiones. [Evaluación por lote y subgrupo](../evaluacion_resumen.csv)

En L20, la reducción de 40 % en las variables de volumen de 112 unidades disparó alertas altas de PSI de probabilidad en los dos horizontes. En L19, el calendario encoló el reentrenamiento de ambos horizontes. La referencia etiquetada para t+3 fue L18. La aprobación en pausa retuvo el turno de t+7 y, cuando ese entrenamiento empezó, la referencia más reciente ya era L22. Se rechazaron ambas propuestas porque la mejora en la tasa de falsos negativos no superó una desviación de validación cruzada. [Alertas](../alertas.csv) · [Comparación y cierre de Kestra](reentrenamiento_calendario_L19.json)

## Prueba controlada del disparador por desempeño

En un esquema y registro aislados se invirtió la probabilidad a t+3 de L20 y L21, con las etiquetas originales y la configuración vigente. La primera caída no activó el disparo. Con la segunda, PR-AUC de 0,0435 y 0,0464 frente a un mínimo de 0,0776, Kestra lanzó el flujo de reentrenamiento y se detuvo para revisión. La mejora del candidato fue de 0,89 puntos porcentuales frente a los 9,37 exigidos y se registró el rechazo. Se conservaron los dos campeones de la corrida de entrega. [Ejecución y comparación](disparo_desempeno.json) · [Script](../../scripts/probar_disparo_desempeno.py)

## Simulación histórica y primera demostración

La [simulación histórica](historica_36_lotes/) del equipo abarca 36 lotes de marzo a octubre de 2026, 109.760 predicciones y ocho decisiones. Conserva los identificadores originales y sustenta las secciones 1–9 del notebook 07. La imagen publicada se comprobó en el registro del flujo de CD. [GitHub Actions](https://github.com/junilai/pset4/actions/runs/46764661890)

Los CSV con sufijo `_local` corresponden a la primera demostración, con una copia de la OBT y las fixtures de los campeones originales del PSet 3. En esa demostración se registraron la deriva desde L20, un rechazo y el cambio temporal de alias para comprobar el rollback. [Corridas de la primera demostración](corridas_local.csv) · [Video](demo_pset4.mp4)

Los notebooks 01–05 conservan el código del PSet 3. Los notebooks 06–07 contienen salidas de la corrida de entrega y el análisis histórico se mantiene en 07. La retroalimentación de los PSets 1 y 2 está incorporada. Queda por recibir la del PSet 3. [Registro de cambios](../cambios.md)
