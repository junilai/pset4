"""
Deriva de datos: cada lote se compara con la distribución de ENTRENAMIENTO del champion.

- PSI por feature: decide la alerta.
    numéricas  -> 10 bins por deciles del entrenamiento (+ un bin para faltantes)
    categóricas-> una categoría por bin (+ "no vista" para categorías nuevas)
- Respaldo estadístico (no decide la alerta, la confirma):
    numéricas  -> Kolmogorov-Smirnov contra la distribución de entrenamiento (101 cuantiles)
    categóricas-> chi-cuadrado de bondad de ajuste
  Con ~6.700 filas por lote estas pruebas detectan diferencias mínimas (p < 0,01 casi
  siempre), por eso se usan como respaldo y no como disparador.

La referencia (bins, proporciones, rangos, categorías) se construye una sola vez con
`construir_referencia(train)` y se guarda en monitoreo/referencia.json.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

EPS = 1e-4                       # evita log(0) cuando un bin queda vacío

# Features de conteo (historia del cantón): son las que pueden derivar por la fuente
CONTEOS = ["n_emergencias", "lag_1d", "lag_7d", "lag_14d", "lag_28d",
           "media_prev_7d", "media_prev_28d", "media_mismo_dia_4s", "media_anio_previo"]
# Calendario: un lote mensual contiene por construcción un solo mes, así que su PSI frente
# al entrenamiento (todos los meses) es alto siempre. Se reporta pero NO genera alerta.
CALENDARIO = ["dia_semana", "dia_semana_obj", "mes_obj", "es_feriado", "es_feriado_t3",
              "es_fin_de_semana_obj"]
CATEGORICAS = ["cod_canton", "region"] + CALENDARIO
NUMERICAS = CONTEOS

# Umbrales de PSI (convención de la industria, verificada con los 11 lotes sin alterar)
PSI_MODERADO = 0.10
PSI_ALTO = 0.25


def _cat(s: pd.Series) -> pd.Series:
    return s.astype("string").fillna("<faltante>")


def construir_referencia(train: pd.DataFrame) -> dict:
    ref = {"numericas": {}, "categoricas": {}, "n_filas": int(len(train))}
    for c in NUMERICAS:
        v = pd.to_numeric(train[c], errors="coerce")
        validos = v.dropna().to_numpy(dtype=float)
        cortes = np.unique(np.quantile(validos, np.linspace(0, 1, 11)[1:-1]))
        bins = np.concatenate([[-np.inf], cortes, [np.inf]])
        # proporciones entre valores PRESENTES: los faltantes se vigilan aparte (pct_faltantes).
        # media_anio_previo falta en todo el primer año del histórico: no es deriva.
        props = np.histogram(validos, bins=bins)[0] / max(len(validos), 1)
        ref["numericas"][c] = {
            "cortes": cortes.tolist(),
            "proporciones": props.tolist(),
            "prop_faltantes": float(v.isna().mean()),
            "cuantiles": np.quantile(validos, np.linspace(0, 1, 101)).tolist(),
            "min": float(validos.min()), "max": float(validos.max()),
        }
    for c in CATEGORICAS:
        p = _cat(train[c]).value_counts(normalize=True)
        ref["categoricas"][c] = {str(k): float(x) for k, x in p.items()}
    return ref


def psi(esperado: np.ndarray, observado: np.ndarray) -> float:
    e = np.clip(np.asarray(esperado, float), EPS, None)
    o = np.clip(np.asarray(observado, float), EPS, None)
    return float(np.sum((o - e) * np.log(o / e)))


def _ks_contra_cuantiles(cuantiles: list, valores: np.ndarray, n_ref: int) -> tuple[float, float]:
    """KS de dos muestras usando la CDF de entrenamiento reconstruida con sus 101 cuantiles."""
    q = np.asarray(cuantiles, float)
    niveles = np.linspace(0, 1, len(q))
    x = np.sort(valores)
    if len(x) == 0:
        return float("nan"), float("nan")
    f_lote = np.arange(1, len(x) + 1) / len(x)
    f_ref = np.interp(x, q, niveles, left=0.0, right=1.0)
    d = float(max(np.max(np.abs(f_lote - f_ref)), np.max(np.abs(f_lote - 1 / len(x) - f_ref))))
    n_ef = len(x) * n_ref / (len(x) + n_ref)
    p = float(stats.kstwo.sf(d, int(round(n_ef))))
    return d, p


def calcular_deriva(lote: pd.DataFrame, ref: dict) -> pd.DataFrame:
    """Una fila por feature: psi, nivel, estadístico y p-valor de la prueba de respaldo,
    % de faltantes, fuera de rango y categorías no vistas."""
    filas = []
    for c, r in ref["numericas"].items():
        v = pd.to_numeric(lote[c], errors="coerce")
        validos = v.dropna().to_numpy(dtype=float)
        bins = np.concatenate([[-np.inf], r["cortes"], [np.inf]])
        obs = np.histogram(validos, bins=bins)[0] / max(len(validos), 1)
        p = psi(np.asarray(r["proporciones"]), obs)
        d, pval = _ks_contra_cuantiles(r["cuantiles"], validos, ref["n_filas"])
        filas.append({"feature": c, "tipo": "numerica", "psi": p, "prueba": "ks", "estadistico": d,
                      "p_valor": pval, "pct_faltantes": float(v.isna().mean()),
                      "pct_faltantes_ref": r["prop_faltantes"],
                      "pct_fuera_rango": float(((validos < 0) | (validos > r["max"] * 1.5)).mean()) if len(validos) else 0.0,
                      "categorias_no_vistas": 0, "media_lote": float(np.mean(validos)) if len(validos) else np.nan,
                      "genera_alerta": True})
    for c, r in ref["categoricas"].items():
        s = _cat(lote[c])
        obs_p = s.value_counts(normalize=True)
        cats = list(r)
        no_vistas = sorted(set(obs_p.index) - set(cats))
        esp = np.array([r[k] for k in cats] + [0.0])
        obs = np.array([obs_p.get(k, 0.0) for k in cats] + [obs_p[no_vistas].sum() if no_vistas else 0.0])
        p = psi(esp, obs)
        conteos = (obs * len(s)).round()
        mask = esp > 0
        chi = stats.chisquare(conteos[mask], esp[mask] / esp[mask].sum() * conteos[mask].sum())
        filas.append({"feature": c, "tipo": "categorica", "psi": p, "prueba": "chi2",
                      "estadistico": float(chi.statistic), "p_valor": float(chi.pvalue),
                      "pct_faltantes": float(lote[c].isna().mean()), "pct_faltantes_ref": 0.0,
                      "pct_fuera_rango": 0.0,
                      "categorias_no_vistas": len(no_vistas), "media_lote": np.nan,
                      "genera_alerta": c not in CALENDARIO})
    out = pd.DataFrame(filas)
    out["nivel_psi"] = np.select([out["psi"] > PSI_ALTO, out["psi"] > PSI_MODERADO],
                                 ["alto", "moderado"], "estable")
    return out
