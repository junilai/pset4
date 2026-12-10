"""Métricas de deriva, calidad de datos, sistema y desempeño por lote (funciones puras, sin E/S).

No importa mlflow ni sklearn (el contenedor de Kestra solo instala pandas, numpy, scipy y pyarrow).
Todas las funciones que devuelven filas usan las columnas
`lote_id, h, tipo, metrica, feature, valor` (`feature` = "" cuando la métrica no es por variable).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src.datos import COLUMNAS_X, FEATURES_CAT

EPS = 1e-4
COLUMNAS_METRICAS = ["lote_id", "h", "tipo", "metrica", "feature", "valor"]
FEATURES_NUM = [c for c in COLUMNAS_X if c not in FEATURES_CAT and c != "cod_canton"]
CATEGORICAS = ["cod_canton", *FEATURES_CAT]


# ---------------------------------------------------------------------------
# PSI, KS, chi²
# ---------------------------------------------------------------------------
def _psi_de_proporciones(p_ref: np.ndarray, p_act: np.ndarray) -> float:
    p_ref, p_act = np.maximum(p_ref, EPS), np.maximum(p_act, EPS)
    return float(np.sum((p_act - p_ref) * np.log(p_act / p_ref)))


def psi_categorica(ref, act) -> float:
    """PSI sobre frecuencias por categoría (unión de categorías; ε para las ausentes)."""
    ref, act = pd.Series(ref).dropna(), pd.Series(act).dropna()
    if ref.empty or act.empty:
        return float("nan")
    cats = sorted(set(ref.astype(str)) | set(act.astype(str)))
    f_ref = ref.astype(str).value_counts(normalize=True).reindex(cats, fill_value=0.0)
    f_act = act.astype(str).value_counts(normalize=True).reindex(cats, fill_value=0.0)
    return _psi_de_proporciones(f_ref.to_numpy(), f_act.to_numpy())


def psi(ref: np.ndarray, act: np.ndarray, bins: int = 10) -> float:
    """PSI de una variable numérica. Cortes por cuantiles de `ref` (np.unique quita aristas repetidas
    por empates); lo que cae fuera del rango de `ref` va a los contenedores extremos. Si `ref` tiene
    <= `bins` valores distintos (binarias, calendario) se compara por valor. ε = 1e-4."""
    ref = np.asarray(ref, dtype=float)
    act = np.asarray(act, dtype=float)
    ref, act = ref[~np.isnan(ref)], act[~np.isnan(act)]
    if ref.size == 0 or act.size == 0:
        return float("nan")
    if np.unique(ref).size <= bins:
        return psi_categorica(ref, act)
    aristas = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    cortes = aristas[1:-1]
    n_cont = len(cortes) + 1
    p_ref = np.bincount(np.digitize(ref, cortes), minlength=n_cont) / ref.size
    p_act = np.bincount(np.digitize(act, cortes), minlength=n_cont) / act.size
    return _psi_de_proporciones(p_ref, p_act)


def ks(ref, act) -> tuple[float, float]:
    """Kolmogorov-Smirnov de dos muestras (estadístico, p-valor). Respaldo del PSI para numéricas."""
    ref, act = np.asarray(ref, dtype=float), np.asarray(act, dtype=float)
    ref, act = ref[~np.isnan(ref)], act[~np.isnan(act)]
    if ref.size == 0 or act.size == 0:
        return float("nan"), float("nan")
    r = stats.ks_2samp(ref, act)
    return float(r.statistic), float(r.pvalue)


def chi2(ref, act) -> tuple[float, float]:
    """Chi² de homogeneidad sobre conteos por categoría (estadístico, p-valor). Respaldo para categóricas."""
    ref, act = pd.Series(ref).dropna().astype(str), pd.Series(act).dropna().astype(str)
    if ref.empty or act.empty:
        return float("nan"), float("nan")
    cats = sorted(set(ref) | set(act))
    tabla = np.vstack([ref.value_counts().reindex(cats, fill_value=0).to_numpy(),
                       act.value_counts().reindex(cats, fill_value=0).to_numpy()])
    if tabla.shape[1] < 2:
        return 0.0, 1.0
    estad, p, _, _ = stats.chi2_contingency(tabla)
    return float(estad), float(p)


def pr_auc(y, prob) -> float:
    """Average precision (igual a sklearn.metrics.average_precision_score), NaN si no hay positivos."""
    y, prob = np.asarray(y, dtype=float), np.asarray(prob, dtype=float)
    if y.sum() == 0:
        return float("nan")
    orden = np.argsort(-prob, kind="mergesort")
    y, prob = y[orden], prob[orden]
    fin = np.r_[np.where(np.diff(prob))[0], len(prob) - 1]  # último índice de cada umbral distinto
    tp = np.cumsum(y)[fin]
    precision = tp / (fin + 1)
    recall = tp / y.sum()
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


# ---------------------------------------------------------------------------
# Métricas por lote
# ---------------------------------------------------------------------------
def _filas(lote_id, h, tipo, metrica, pares: list[tuple[str, float]]) -> list[dict]:
    return [{"lote_id": lote_id, "h": h, "tipo": tipo, "metrica": metrica, "feature": f, "valor": float(v)}
            for f, v in pares]


def metricas_lote(lote: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    """Datos y modelo de un lote (un horizonte) contra la referencia de entrenamiento.

    `lote` trae COLUMNAS_X + lote_id + h (+ `probabilidad`, `decision` si ya hay predicciones).
    """
    lote_id, h = str(lote["lote_id"].iloc[0]), int(lote["h"].iloc[0])
    filas: list[dict] = _filas(lote_id, h, "datos", "filas", [("", len(lote))])
    por_feature: dict[str, list[tuple[str, float]]] = {k: [] for k in (
        "faltantes_pct", "fuera_rango_pct", "psi", "ks_estadistico", "ks_pvalor",
        "chi2_estadistico", "chi2_pvalor", "categorias_no_vistas", "no_vistas_pct")}
    for c in COLUMNAS_X:
        por_feature["faltantes_pct"].append((c, 100 * lote[c].isna().mean()))
    for c in FEATURES_NUM:
        act, r = pd.to_numeric(lote[c], errors="coerce").to_numpy(), pd.to_numeric(ref[c], errors="coerce").to_numpy()
        validos = act[~np.isnan(act)]
        fuera = ((validos < np.nanmin(r)) | (validos > np.nanmax(r))).mean() * 100 if validos.size else 0.0
        por_feature["fuera_rango_pct"].append((c, fuera))
        por_feature["psi"].append((c, psi(r, act)))
        e, p = ks(r, act)
        por_feature["ks_estadistico"].append((c, e))
        por_feature["ks_pvalor"].append((c, p))
    for c in CATEGORICAS:
        vistas = set(ref[c].dropna().astype(str))
        valores = lote[c].dropna().astype(str)
        nuevas = valores[~valores.isin(vistas)]
        por_feature["categorias_no_vistas"].append((c, nuevas.nunique()))
        por_feature["no_vistas_pct"].append((c, 100 * len(nuevas) / max(len(valores), 1)))
        por_feature["psi"].append((c, psi_categorica(ref[c], lote[c])))
        e, p = chi2(ref[c], lote[c])
        por_feature["chi2_estadistico"].append((c, e))
        por_feature["chi2_pvalor"].append((c, p))
    for metrica, pares in por_feature.items():
        filas += _filas(lote_id, h, "datos", metrica, [(f, v) for f, v in pares if not np.isnan(v)])
    if "probabilidad" in lote and lote["probabilidad"].notna().any():
        prob = lote["probabilidad"].dropna().to_numpy(dtype=float)
        pares = [("prob_media", prob.mean()), ("prob_p50", np.quantile(prob, .5)),
                 ("prob_p90", np.quantile(prob, .9)), ("prob_max", prob.max())]
        if "probabilidad" in ref:
            pares.append(("psi_probabilidad", psi(ref["probabilidad"].to_numpy(), prob)))
        filas += [r for m, v in pares if not np.isnan(v) for r in _filas(lote_id, h, "modelo", m, [("", v)])]
    if "decision" in lote and len(lote):
        filas += _filas(lote_id, h, "modelo", "tasa_alertas", [("", (lote["decision"] == "alertar").mean())])
    return pd.DataFrame(filas, columns=COLUMNAS_METRICAS)


def metricas_sistema(solicitudes: pd.DataFrame, lote_id: str, h: int) -> pd.DataFrame:
    """Sistema a partir del log de solicitudes (status, latencia_ms, n); vacío si no hay solicitudes."""
    if solicitudes is None or solicitudes.empty:
        return pd.DataFrame(columns=COLUMNAS_METRICAS)
    st = solicitudes["status"].astype(int)
    lat = solicitudes["latencia_ms"].astype(float)
    pares = [("solicitudes", len(solicitudes)), ("filas_enviadas", solicitudes["n"].sum()),
             ("tasa_4xx", st.between(400, 499).mean()), ("tasa_5xx", (st >= 500).mean()),
             ("latencia_p50_ms", np.percentile(lat, 50)), ("latencia_p95_ms", np.percentile(lat, 95))]
    return pd.DataFrame([r for m, v in pares for r in _filas(lote_id, h, "sistema", m, [("", v)])],
                        columns=COLUMNAS_METRICAS)


def metricas_desempeno(evaluacion: pd.DataFrame, lote_id: str, h: int) -> pd.DataFrame:
    """Desempeño de un lote ya madurado (filas de EVALUACION: y, probabilidad, decision, decision_regla).

    Los falsos negativos siempre van con el número de alertas emitidas (spec §8b): el modelo en su
    umbral de producción, la regla de negocio y "no hacer nada" (0 alertas, todo positivo es FN).
    """
    y = evaluacion["y"].to_numpy(dtype=int)
    al_modelo = (evaluacion["decision"] == "alertar").to_numpy()
    al_regla = (evaluacion["decision_regla"] == "alertar").to_numpy()
    pares = [("filas_evaluadas", len(y)), ("positivos", y.sum()), ("pr_auc", pr_auc(y, evaluacion["probabilidad"])),
             ("alertas_modelo", al_modelo.sum()), ("fn_modelo", ((y == 1) & ~al_modelo).sum()),
             ("tasa_alertas_modelo", al_modelo.mean()),
             ("alertas_regla", al_regla.sum()), ("fn_regla", ((y == 1) & ~al_regla).sum()),
             ("alertas_nada", 0), ("fn_nada", y.sum())]
    return pd.DataFrame([r for m, v in pares if not np.isnan(v) for r in _filas(lote_id, h, "desempeno", m, [("", v)])],
                        columns=COLUMNAS_METRICAS)
