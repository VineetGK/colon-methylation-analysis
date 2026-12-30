"""Replication in GEO GSE48684 and a small cross-cohort classifier."""
import numpy as np
import pandas as pd
from scipy import stats as st
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as c
from .stats import bh


def region_means(dmrs, probes, geo):
    """Mean GEO beta per region (rows) and sample (columns)."""
    owner = pd.Series(np.repeat(dmrs.index.to_numpy(), dmrs["n_cpgs"]),
                      index=np.concatenate([probes[i:j] for i, j in zip(dmrs["i"], dmrs["j"])]))
    sub = geo.loc[geo.index.intersection(owner.index)]
    return sub.groupby(owner.reindex(sub.index)).mean().reindex(dmrs.index)


def replicate(dmrs, probes, geo, groups):
    means = region_means(dmrs, probes, geo)
    normal = means.loc[:, groups.str.startswith("normal").to_numpy()]
    out = dmrs.copy()
    for stage in ("adenoma", "cancer"):
        g = means.loc[:, (groups == stage).to_numpy()]
        d = g.mean(axis=1) - normal.mean(axis=1)
        p = st.ttest_ind(g, normal, axis=1, equal_var=False, nan_policy="omit").pvalue
        out[f"{stage}_delta"] = d
        out[f"{stage}_fdr"] = bh(np.ma.filled(p, np.nan))
        same = np.sign(d) == np.sign(out["delta_beta"])
        out[f"{stage}_replicated"] = same & (out[f"{stage}_fdr"] < c.FDR)
    return out, means


def negative_controls(dmrs, probes, geo, groups, repeats=20, seed=c.SEED):
    """Mean share of regions that 'replicate' in cancer when they should not.

    shuffled_labels: sample labels are permuted, so no group difference is real.
    shuffled_probes: each region keeps its size but takes unrelated probes, which shows how
    often a random part of the array would agree.
    """
    rng = np.random.default_rng(seed)
    labels, random = [], []
    for _ in range(repeats):
        g = pd.Series(rng.permutation(groups.to_numpy()), index=groups.index)
        labels.append(replicate(dmrs, probes, geo, g)[0]["cancer_replicated"].mean())
        moved = rng.permutation(probes)
        random.append(replicate(dmrs, moved, geo, groups)[0]["cancer_replicated"].mean())
    return {"shuffled_labels": float(np.mean(labels)), "shuffled_probes": float(np.mean(random))}


def classify(tumour, normal, geo, groups, k=200):
    """Train on TCGA only, then score GEO once. Nothing is tuned or selected on GEO."""
    shared = tumour.index[tumour.notna().all(axis=1) & normal.notna().all(axis=1)]
    shared = shared.intersection(geo.index[geo.notna().all(axis=1)])
    x = np.vstack([tumour.loc[shared].T, normal.loc[shared].T])
    y = np.r_[np.ones(tumour.shape[1]), np.zeros(normal.shape[1])]
    model = make_pipeline(
        SelectKBest(f_classif, k=k), StandardScaler(),
        LogisticRegression(solver="saga", l1_ratio=0.5, alpha=10, max_iter=5000,
                           random_state=c.SEED))
    model.fit(x, y)
    prob = pd.Series(model.predict_proba(geo.loc[shared].T.to_numpy())[:, 1], index=geo.columns)
    is_normal = groups.str.startswith("normal")
    res = {"candidate_probes": len(shared), "selected_probes": k,
           "nonzero_weights": int((model[-1].coef_ != 0).sum())}
    for stage in ("cancer", "adenoma"):
        m = (groups == stage) | is_normal
        truth = (groups[m] == stage).to_numpy()
        res[f"{stage}_auc"] = float(roc_auc_score(truth, prob[m]))
        res[f"{stage}_balanced_accuracy"] = float(balanced_accuracy_score(truth, prob[m] > 0.5))
    return res, prob
