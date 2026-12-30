"""Moderated paired t-test (the limma empirical Bayes model) and helpers."""
import numpy as np
from scipy import stats
from scipy.special import digamma, polygamma


def m_values(beta, clip=0.01):
    b = np.clip(np.asarray(beta, dtype="float64"), clip, 1 - clip)
    return np.log2(b / (1 - b))


def bh(p):
    """Benjamini-Hochberg adjusted p-values. NaN stays NaN."""
    p = np.asarray(p, dtype="float64")
    out = np.full(p.shape, np.nan)
    ok = np.where(~np.isnan(p))[0]
    order = ok[np.argsort(p[ok])]
    n = len(order)
    if n:
        q = p[order] * n / np.arange(1, n + 1)
        out[order] = np.minimum(np.minimum.accumulate(q[::-1])[::-1], 1)
    return out


def trigamma_inverse(x):
    y = 0.5 + 1 / x
    for _ in range(50):
        tri = polygamma(1, y)
        step = tri * (1 - tri / x) / polygamma(2, y)
        y += step
        if abs(step / y) < 1e-10:
            break
    return float(y)


def fit_prior(s2, df):
    """Method-of-moments prior (d0, s0^2) for a scaled F distribution (Smyth 2004)."""
    ok = (s2 > 0) & (df > 0)
    s2, df = s2[ok], df[ok]
    e = np.log(s2) - digamma(df / 2) + np.log(df / 2)
    excess = e.var(ddof=1) - polygamma(1, df / 2).mean()
    if excess <= 0:
        return np.inf, float(np.exp(e.mean()))
    d0 = 2 * trigamma_inverse(excess)
    return d0, float(np.exp(e.mean() + digamma(d0 / 2) - np.log(d0 / 2)))


def moderated_paired(tumour, normal):
    """Moderated t-test on paired differences; rows are features, columns are patients.

    Working on differences removes everything constant within a patient, such as age,
    sex and genotype.
    """
    d = np.asarray(tumour, dtype="float64") - np.asarray(normal, dtype="float64")
    n = (~np.isnan(d)).sum(axis=1)
    mean = np.nanmean(d, axis=1)
    s2 = np.nanvar(d, axis=1, ddof=1)
    df = n - 1.0
    d0, s02 = fit_prior(s2, df)
    if np.isinf(d0):
        post, total = np.full_like(s2, s02), np.full_like(s2, np.inf)
    else:
        post, total = (d0 * s02 + df * s2) / (d0 + df), df + d0
    t = mean / np.sqrt(post / n)
    p = 2 * stats.t.sf(np.abs(t), total)
    return {"diff": mean, "t": t, "p": p, "fdr": bh(p), "d0": d0, "s02": s02}
