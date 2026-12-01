"""Crea, compara y registra un challenger con aprobación explícita."""
from datetime import date, datetime, timedelta, timezone
import math
from uuid import uuid4

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score

from src.datos import COLUMNAS_X, construir_tabla_modelado
from src.experimento import score_regla_negocio, umbral_negocio
from src.politica import DESV_CV, HORIZONTE, MODELO
from src.preparar import registrar
from src.validacion import pliegues_temporales


def medir(y, score, umbral):
    alertas = score >= umbral
    return {"fn": int((y & ~alertas).sum()), "fp": int((~y & alertas).sum()),
            "precision": float(y[alertas].mean()) if alertas.any() else 0.,
            "pr_auc": float(average_precision_score(y, score)) if y.any() else 0.}


def gate(champion, challenger, baseline_fn, diferencias):
    mejora = (champion["fn"] - challenger["fn"]) / max(baseline_fn, 1)
    margen = float(np.std(diferencias, ddof=1)) if len(diferencias) >= 3 else None
    habilitado = (baseline_fn > 0 and margen is not None and mejora > margen
                  and challenger["fn"] <= .90 * baseline_fn
                  and challenger["pr_auc"] >= champion["pr_auc"] - DESV_CV
                  and challenger["precision"] >= max(.20, champion["precision"]))
    return {"apto": bool(habilitado), "mejora_fn": mejora, "margen_pareado": margen,
            "desv_cv_pset3": DESV_CV, "ventanas": len(diferencias)}


class Reentrenamiento:
    def __init__(self, simulacion):
        self.sim = simulacion
        self.db, self.reg = simulacion.db, simulacion.registro

    def preparar(self, lote, motivo):
        import mlflow

        datos = self.db.obtener("monitoreo", lote)
        if not datos or not datos["maduro"]:
            raise ValueError("El lote de evaluación aún no tiene etiquetas completas")
        if motivo == "desempeno" and not datos["disparar_reentreno"]:
            raise ValueError("Se requieren dos lotes maduros consecutivos con bajo desempeño")
        if motivo == "investigacion_replay" and not (datos["inducido"] and self.sim.source == "local"):
            raise ValueError("La investigación de deriva inducida pertenece al replay local")
        if motivo not in {"desempeno", "calendario", "investigacion_replay"}:
            raise ValueError("Motivo no permitido")
        ultimos = sorted((r for r in self.db.leer("monitoreo") if r["maduro"]), key=lambda r: r["hasta"])
        if not ultimos or ultimos[-1]["lote"] != lote:
            raise ValueError("La evaluación requiere el lote etiquetado más reciente")
        ref = self.reg.actual(renovar=True)
        if ref is None:
            raise ValueError("El champion debe estar disponible")
        if datos["desde"] <= ref.corte:
            raise ValueError("El champion ya utilizó fechas de la evaluación")
        for evento in self.db.leer("reentrenamientos"):
            if evento["lote"] == lote and evento["champion_version"] == ref.version:
                return evento
        desde, hasta = date.fromisoformat(datos["desde"]), date.fromisoformat(datos["hasta"])
        if (hasta - desde).days < 13:
            raise ValueError("El lote de comparación requiere al menos 14 días para estimar variación")
        ventana = desde - timedelta(days=730)
        tabla = construir_tabla_modelado(self.sim.obt(ventana - timedelta(days=28), desde - timedelta(days=1)), HORIZONTE)
        train = tabla[(tabla.fecha >= pd.Timestamp(ventana)) & (tabla.fecha_obj < pd.Timestamp(desde))].reset_index(drop=True)
        p90 = self.sim.perfil["p90"]
        niveles = np.array([p90.get(f"{c}:{d}", np.nan) for c, d in zip(train.cod_canton, train.dow_obj)])
        if len(train) < 1000 or not np.isfinite(niveles).all():
            raise ValueError("No hay histórico y P90 completos para entrenar")
        y = (train.n_obj.to_numpy() > niveles)
        x = train[COLUMNAS_X]
        if len(np.unique(y)) != 2:
            raise ValueError("El reentrenamiento requiere ambas clases")
        # El estimador y la preparación son clones exactos. Calibra el umbral por OOF
        # con dos pliegues con purga, sin tocar el lote comparativo.
        y_oof, scores_oof, regla_oof = [], [], []
        for tr, val in pliegues_temporales(train, HORIZONTE, n_splits=2):
            base = clone(ref.modelo).fit(x.iloc[tr], y[tr])
            y_oof.extend(y[val])
            scores_oof.extend(base.predict_proba(x.iloc[val])[:, 1])
            regla_oof.extend(score_regla_negocio(train.prom_4_mismo_dia.iloc[val], niveles[val]))
        y_oof, scores_oof, regla_oof = map(np.asarray, (y_oof, scores_oof, regla_oof))
        pred_base = regla_oof > 0
        precision_ref = float(y_oof[pred_base].mean()) if pred_base.any() else .20
        umbral = min(1., umbral_negocio(y_oof, scores_oof, precision_min=max(.20, precision_ref)))
        nuevo = clone(ref.modelo).fit(x, y)
        eval_rows = [p for p in self.db.leer("predicciones") if p["lote"] == lote and "target" in p]
        eval_x = pd.DataFrame([p["entradas"] for p in eval_rows], columns=COLUMNAS_X)
        eval_y = np.array([p["target"] for p in eval_rows], dtype=bool)
        if eval_y.sum() < 30:
            raise ValueError("El lote de comparación requiere 30 positivos como mínimo")
        sc = ref.modelo.predict_proba(eval_x)[:, 1]
        sn = nuevo.predict_proba(eval_x)[:, 1]
        mc, mn = medir(eval_y, sc, ref.umbral), medir(eval_y, sn, umbral)
        regla = np.array([p["decision_baseline"] for p in eval_rows], dtype=bool)
        fechas = np.array([date.fromisoformat(p["fecha"]) for p in eval_rows])
        diferencias = []
        for dias in np.array_split(np.unique(fechas), 3):
            m = np.isin(fechas, dias)
            n_base = int((eval_y[m] & ~regla[m]).sum())
            if n_base:
                diferencias.append((medir(eval_y[m], sc[m], ref.umbral)["fn"] -
                                    medir(eval_y[m], sn[m], umbral)["fn"]) / n_base)
        fn_base = int((eval_y & ~regla).sum())
        criterio = gate(mc, mn, fn_base, diferencias)
        evento_id = uuid4().hex
        manifest = {**self.sim.perfil["manifest"], "train_start": train.fecha.min().date().isoformat(),
                    "train_end": train.fecha_obj.max().date().isoformat(), "umbral_negocio": umbral,
                    "lote_evaluacion": lote, "champion_anterior": ref.version, "evento": evento_id}
        metrics = {"pr_auc_lote": mn["pr_auc"], "fn_lote": mn["fn"], "precision_lote": mn["precision"],
                   "fn_champion_lote": mc["fn"], "fn_regla_lote": fn_base, "pr_auc_oof": float(average_precision_score(y_oof, scores_oof))}
        mlflow.set_tracking_uri(self.reg.uri)
        mlflow.set_registry_uri(self.reg.uri)
        version, run_id = registrar(nuevo, x, manifest, metrics,
                                    {"fase": "reentrenamiento", "motivo": motivo, "entorno": "reentrenamiento"})
        self.reg.client().set_registered_model_alias(MODELO, "challenger", version)
        evento = {"id": evento_id, "lote": lote, "motivo": motivo, "champion_version": ref.version,
                  "challenger_version": version, "run_id": run_id, "comparacion_champion": mc,
                  "comparacion_challenger": mn, "fn_baseline": fn_base, "regla": criterio,
                  "train_start": manifest["train_start"], "train_end": manifest["train_end"],
                  "precision_minima_oof": precision_ref, "umbral": umbral,
                  "timestamp": datetime.now(timezone.utc).isoformat(), "estado": "pendiente"}
        self.db.guardar("reentrenamientos", [(evento_id, evento)])
        return evento

    def decidir(self, evento, aprueba, motivo, persona):
        cambios = self.db.obtener("reentrenamientos", evento)
        if not cambios:
            raise ValueError("Reentrenamiento desconocido")
        if cambios["estado"] != "pendiente":
            return cambios
        cliente = self.reg.client()
        anterior = str(cliente.get_model_version_by_alias(MODELO, "champion").version)
        candidata = str(cliente.get_model_version_by_alias(MODELO, "challenger").version)
        if aprueba and cambios["regla"]["apto"]:
            if anterior not in {cambios["champion_version"], candidata} or candidata != cambios["challenger_version"]:
                raise ValueError("El registro cambió. Vuelve a evaluar la comparación.")
            if anterior != candidata:
                cliente.set_registered_model_alias(MODELO, "champion", candidata)
            estado = "promovido"
        else:
            estado = "rechazado" if not aprueba else "rechazado_por_regla"
        cambios.update(estado=estado, motivo_decision=motivo, aprobado_por=persona,
                       decidido_en=datetime.now(timezone.utc).isoformat())
        self.db.guardar("reentrenamientos", [(evento, cambios)], actualizar=True)
        self.reg.actual(renovar=True)
        return cambios
