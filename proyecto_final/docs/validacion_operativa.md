# Evidencia técnica y validación operativa pendiente

## Cobertura y P90

El snapshot histórico de julio de 2021 a agosto de 2026 contiene 422.912 filas con clave única, correspondientes a 224 unidades geográficas y 1.888 días por unidad. Cada unidad registra incidentes en los 62 meses. Hay 26.716 días con cero incidentes. El spine confirma la continuidad de la serie y los meses con incidentes confirman la presencia de cada unidad en la fuente consolidada. La auditoría usa la geografía vigente, incluida la reasignación histórica de Sevilla Don Bosco. [Cobertura por unidad](resultados/cobertura_cantonal.csv) · [Modelo dimensional](modelo_dimensional.md)

Para estudiar la sensibilidad del P90 se compararon dos años completos previos al hold-out del PSet 3, 2023 y 2025. Se aplicó el mismo cuantil por cantón y día de semana y se formaron cuartiles por volumen medio anterior a marzo de 2026. El cuartil bajo tiene 56 unidades y 392 pares cantón × día de semana. El corte entero cambió en el 63,0 % de los pares. La mediana del cambio absoluto fue un incidente. En 2025, un 8,15 % de los días de este cuartil superó el P90 de 2023. Se conserva el P90 del entrenamiento para las comparaciones de producción y se documenta la sensibilidad de la etiqueta en zonas de bajo volumen. [Estabilidad por cuartil](resultados/estabilidad_p90.csv) · [Script](../scripts/verificar_cobertura_p90.py)

## Beneficio y carga de revisión en la simulación histórica

La tasa de omisiones complementa el análisis técnico. Para evaluar la decisión se cuenta cuántos picos adicionales quedaron cubiertos y cuántas revisiones genera la lista comparada con la regla estacional. Los conteos usan los lotes con etiqueta completa por horizonte.

| Horizonte | Omisiones evitadas | Revisiones adicionales | Revisiones adicionales por omisión evitada | Omisiones evitadas a igual número de alertas |
|---|---:|---:|---:|---:|
| t+3 | 731 | 2.218 | 3,03 | 1,06 % |
| t+7 | 430 | 1.233 | 2,87 | 0,97 % |

Como análisis de sensibilidad, si cada aviso adicional cuesta una revisión y cada omisión evitada tiene el mismo valor, el costo por revisión tendría que ser inferior al 33,0 % del valor de anticipar un pico a t+3 y al 34,9 % a t+7. Para reproducir el cálculo, se suman las filas `tipo=total` por horizonte y se divide la diferencia de falsos negativos por la diferencia de alertas. La simulación cuantifica cobertura y carga. El valor de una revisión y el impacto sobre tiempos de respuesta requieren datos del piloto. [Resultados históricos por lote](evidencia/historica_36_lotes/evaluacion_resumen.csv)

En la corrida de entrega L12–L23, se evitaron 120 omisiones con 478 revisiones adicionales a t+3 y 70 con 246 revisiones adicionales a t+7. A igual número de alertas, se evitaron 16 y 13 omisiones. [Resultados de entrega por lote](evaluacion_resumen.csv)

## Qué requiere validación con el ECU 911

| Supuesto | Cómo verificarlo |
|---|---|
| El proceso de turnos se apoya en patrones estacionales y admite una alerta adicional. | Describir el proceso actual con un responsable de turnos y confirmar el punto de decisión, el rol y la regla realmente usada. |
| Los equipos pueden tomar una acción útil con 3 o 7 días de antelación. | En un piloto en sombra de ocho semanas en 2–3 cantones, registrar el horizonte, la decisión posible, su plazo y cuántas alertas terminaron en una acción viable. |
| Los datos estarían disponibles con la oportunidad necesaria. | Medir el retraso entre el cierre del día y la entrega del dato operativo. La publicación mensual permite evaluar retrospectivamente. |
| La carga de revisión se justifica con la mejora. | Cronometrar el tiempo de revisión y registrar falsos avisos, omisiones y cobertura por tamaño del cantón. Acordar un presupuesto de revisiones con Operaciones antes de habilitar un piloto en vivo. |

La regla estacional es el comparador del proyecto. El proceso real del ECU 911, la capacidad de actuar y el beneficio operativo siguen pendientes de validar con la institución.
