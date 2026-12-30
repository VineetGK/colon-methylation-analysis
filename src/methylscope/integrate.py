"""Link promoter methylation to gene expression."""
import numpy as np
import pandas as pd
from scipy import stats as st

from . import config as c
from .stats import bh, moderated_paired


IMMUNE = ["PTPRC", "CD53", "LAPTM5", "CD2", "CD3E", "CD48"]
STROMA = ["COL1A2", "COL3A1", "DCN", "LUM", "FBN1", "THY1"]


def partial_spearman(x, y, covariates):
    """Spearman correlation of x and y after removing ranked covariates from both."""
    z = np.column_stack([np.ones(len(x))] + [st.rankdata(v) for v in covariates])
    rx, ry = (r - z @ np.linalg.lstsq(z, r, rcond=None)[0]
              for r in (st.rankdata(x), st.rankdata(y)))
    rho = float(np.corrcoef(rx, ry)[0, 1])
    df = len(x) - 2 - len(covariates)
    return rho, float(2 * st.t.sf(abs(rho) * np.sqrt(df / (1 - rho ** 2)), df))


def promoter_expression(dmrs, tumour, normal, rna):
    """One row per gene with a significant promoter region.

    The correlation uses tumours only. Pooling tumour and normal would produce a
    correlation for any gene that differs between the two tissues. It is repeated after
    adjusting for immune and stromal content, because a tumour with more normal cells has
    both lower tumour methylation and higher expression of genes those cells use.
    """
    t_rna, n_rna = rna["tumour"], rna["normal"]
    paired = sorted(set(t_rna.columns) & set(n_rna.columns))
    de = moderated_paired(t_rna[paired], n_rna[paired])
    de = pd.DataFrame({k: de[k] for k in ("diff", "p", "fdr")}, index=rna.index)
    both = [p for p in tumour.columns if p in t_rna.columns]
    score = [t_rna.loc[m, both].sub(t_rna.loc[m, both].mean(axis=1), axis=0).mean()
             for m in (IMMUNE, STROMA)]
    rows, seen = [], set()
    for r in dmrs[dmrs["fwer"] <= 0.05].itertuples():   # already sorted by area
        for g in filter(None, r.promoter_genes.split(";")):
            if g in seen or g not in rna.index:
                continue
            seen.add(g)
            if max(t_rna.loc[g].median(), n_rna.loc[g].median()) < 1:
                continue                                 # not expressed in either tissue
            meth = tumour.iloc[r.i:r.j][both].mean()
            expr = t_rna.loc[g, both]
            rho, p = st.spearmanr(meth, expr)
            adj, adj_p = partial_spearman(meth, expr, score)
            rows.append({"gene": g, "direction": r.direction, "chrom": r.chrom, "start": r.start,
                         "end": r.end, "n_cpgs": r.n_cpgs, "delta_beta": r.delta_beta,
                         "log2fc": de.loc[g, "diff"], "expr_fdr": de.loc[g, "fdr"],
                         "rho_tumour": rho, "rho_p": p, "rho_adjusted": adj,
                         "adjusted_p": adj_p})
    out = pd.DataFrame(rows)
    out["rho_fdr"] = bh(out["rho_p"])
    out["adjusted_fdr"] = bh(out["adjusted_p"])
    out["silenced_unadjusted"] = ((out["direction"] == "hyper") & (out["log2fc"] < 0) &
                                  (out["expr_fdr"] < c.FDR) & (out["rho_tumour"] < 0) &
                                  (out["rho_fdr"] < c.FDR))
    out["silenced"] = (out["silenced_unadjusted"] & (out["rho_adjusted"] < 0) &
                       (out["adjusted_fdr"] < c.FDR))
    return out.sort_values("rho_adjusted").reset_index(drop=True), len(paired), len(both)
