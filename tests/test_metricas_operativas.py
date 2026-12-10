from datetime import timedelta

from monitoreo.alertas import evaluar
from src.metricas_operativas import ALERTA, comparar_cupo_semanal, resumen
from src.simulacion import plan_estres


def fila(fecha, canton, probabilidad, target, regla=False):
    return {"fecha": fecha, "entradas": {"cod_canton": canton}, "probabilidad": probabilidad,
            "target": target, "decision_baseline": regla,
            "decision": ALERTA if probabilidad and probabilidad >= .5 else "mantener_planificacion"}


def test_cupo_semanal_utiliza_la_regla_de_cada_semana_y_desempata_por_canton():
    filas = [fila("2026-03-02", "0001", .6, 0, True), fila("2026-03-02", "0002", .6, 1),
             fila("2026-03-09", "0001", .9, 0), fila("2026-03-09", "0002", .8, 1)]
    semanas = comparar_cupo_semanal(filas[::-1])
    assert [(s["alertas_regla"], s["fn_modelo_cupo"]) for s in semanas] == [(1, 1), (0, 1)]
    assert semanas == comparar_cupo_semanal(filas)
    assert resumen(filas)["fn_modelo_cupo"] == 2
    assert resumen(filas)["prevalencia"] == .5


def test_cupo_indisponible_si_falta_una_puntuacion():
    filas = [fila("2026-03-02", "0001", None, 1, True), fila("2026-03-02", "0002", .6, 0)]
    assert resumen(filas)["fn_modelo_cupo"] is None
    assert not comparar_cupo_semanal(filas)[0]["comparable"]


def test_tasa_base_genera_aviso_y_no_dispara_reentrenamiento():
    metrica = {"pr_auc": .43, "positivos": 120, "reduccion_fn": .2, "prevalencia": .4, "evaluadas": 300}
    _, caida, reentrena, avisos = evaluar("L01", [], metrica, {}, [], referencia_positivos=.08)
    assert not caida and not reentrena
    assert [a["tipo"] for a in avisos] == ["tasa_base"]


def test_estres_requiere_caidas_en_periodos_adyacentes():
    previo, ultimo = plan_estres()
    assert previo[2] == ultimo[1] - timedelta(days=1)
    m = {"pr_auc": .08, "positivos": 120, "reduccion_fn": .2}
    anteriores = [{"caida": True, "hasta": previo[2].isoformat()}]
    assert evaluar(ultimo[0], [], m, {}, anteriores, cierre_anterior=previo[2].isoformat())[2]
    assert not evaluar(ultimo[0], [], m, {}, anteriores, cierre_anterior="2026-08-07")[2]
