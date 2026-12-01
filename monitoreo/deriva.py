"""PSI por variable y contraste secundario con ajuste por comparaciones múltiples."""
import numpy as np
import pandas as pd
from scipy.stats import chisquare, ks_2samp

from src.datos import COLUMNAS_X

CATEGORICAS = {"region", "cod_canton", "dia_semana", "dow_obj", "mes_obj", "es_feriado", "es_feriado_obj"}


def categorias(s):
    return s.astype("string").dropna().value_counts().to_dict()


def construir_perfil(train):
    perfil = {}
    for c in COLUMNAS_X:
        s = train[c]
        if c in CATEGORICAS:
            perfil[c] = {"categorias": categorias(s), "n": len(s), "faltantes_ref": int(s.isna().sum())}
            continue
        a = s.dropna().to_numpy(dtype=float)
        bordes = np.unique(np.quantile(a, np.arange(0.1, 1, 0.1)))
        bins = [-np.inf, *bordes, np.inf]
        muestra = np.random.default_rng(42).choice(a, min(5000, len(a)), replace=False)
        perfil[c] = {"bordes": bordes.tolist(), "conteos": np.histogram(a, bins)[0].tolist(),
                     "min": float(a.min()), "max": float(a.max()), "muestra": muestra.tolist(),
                     "n": len(s), "faltantes_ref": int(s.isna().sum())}
    return perfil


def psi(base, actual):
    p = (np.asarray(base, dtype=float) + .5) / (sum(base) + .5 * len(base))
    q = (np.asarray(actual, dtype=float) + .5) / (sum(actual) + .5 * len(actual))
    return float(np.sum((q - p) * np.log(q / p)))


def comparar(perfil, lote):
    salida = []
    for c, ref in perfil.items():
        s = lote[c]
        faltantes = int(s.isna().sum())
        fuera = nuevas = 0
        p = None
        if "categorias" in ref:
            conteos = categorias(s)
            base = ref["categorias"]
            keys = sorted(base.keys() | conteos.keys())
            a = [base.get(k, 0) for k in keys]
            b = [conteos.get(k, 0) for k in keys]
            nuevas = sum(val for k, val in conteos.items() if k not in base)
            # Combina categorías con esperado < 5. Reporta nulo si no hay dos grupos válidos.
            probs = (np.asarray(a, dtype=float) + .5) / (sum(a) + .5 * len(a))
            e = probs * sum(b)
            mask = e >= 5
            obs, exp = np.asarray(b)[mask].tolist(), e[mask].tolist()
            if e[~mask].sum() >= 5:
                obs.append(int(np.asarray(b)[~mask].sum()))
                exp.append(float(e[~mask].sum()))
            elif exp:
                obs[-1] += int(np.asarray(b)[~mask].sum())
                exp[-1] += float(e[~mask].sum())
            if len(exp) >= 2:
                p = float(chisquare(obs, exp).pvalue)
            prueba = "chi2"
        else:
            a = ref["conteos"]
            x = s.dropna().to_numpy(dtype=float)
            b = np.histogram(x, [-np.inf, *ref["bordes"], np.inf])[0].tolist()
            fuera = int(((x < ref["min"]) | (x > ref["max"])).sum())
            if len(x):
                p = float(ks_2samp(ref["muestra"], x, method="asymp").pvalue)
            prueba = "KS"
        salida.append({"feature": c, "psi": psi([*a, ref["faltantes_ref"]], [*b, faltantes]),
                       "faltantes_pct": faltantes / len(s), "fuera_rango_pct": fuera / len(s),
                       "nuevas_pct": nuevas / len(s), "prueba": prueba, "p": p,
                       "p_ajustada": min(1., p * len(perfil)) if p is not None else None})
    return salida
