"""Run the pipeline: `methylscope download`, `methylscope analyse` or `methylscope all`."""
import argparse
import json
import time

import numpy as np
import pandas as pd

from . import config as c
from . import data, download, enrichment, integrate, plots, regions, stats, validate


def markers_table(anno, res, dmrs, tumour):
    """Pre-specified literature markers, using promoter CpGs that sit in CpG islands."""
    rows = []
    for g in c.MARKERS:
        m = ((anno["context"] == "Island") &
             anno["promoter"].str.split(";").map(lambda x: g in x)).to_numpy()
        reg = dmrs[dmrs["promoter_genes"].str.split(";").map(lambda x: g in x)]
        row = {"gene": g, "island_promoter_cpgs": int(m.sum())}
        if m.any():
            r = res[m]
            top = r["delta_beta"].abs().idxmax()
            row |= {"mean_delta_beta": r["delta_beta"].mean(), "called_cpgs": int(r["dmp"].sum()),
                    "top_cpg": top, "top_delta_beta": r.loc[top, "delta_beta"],
                    "top_fdr": r.loc[top, "fdr"],
                    "tumours_above_0.3": int((tumour[m].mean() > 0.3).sum())}
        row |= {"dmrs": len(reg), "best_dmr_fwer": reg["fwer"].min() if len(reg) else np.nan}
        rows.append(row)
    return pd.DataFrame(rows)


def analyse():
    t0 = time.time()

    def log(msg):
        print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)

    c.TABLES.mkdir(parents=True, exist_ok=True)
    out = {}
    anno, tumour, normal, steps = data.load_tcga()
    out["probes"], out["pairs"] = steps, tumour.shape[1]
    log(f"{steps['low_missing']:,} CpGs, {tumour.shape[1]} pairs")

    # Principal components on complete probes
    both = np.hstack([normal.to_numpy("float32"), tumour.to_numpy("float32")])
    x = stats.m_values(both[~np.isnan(both).any(axis=1)]).T
    x -= x.mean(axis=0)
    w, v = np.linalg.eigh(x @ x.T)
    w, v = w[::-1], v[:, ::-1]
    group = np.array(["normal"] * normal.shape[1] + ["tumour"] * tumour.shape[1])
    expl = w / w.sum()
    plots.pca(v[:, :2] * np.sqrt(np.maximum(w[:2], 0)), expl, group)
    out["pca_explained"] = expl[:2].tolist()

    # Single CpGs: test on M-values, report effect sizes as beta
    r = stats.moderated_paired(stats.m_values(tumour), stats.m_values(normal))
    res = pd.DataFrame({k: r[k] for k in ("t", "p", "fdr")}, index=anno.index)
    res.insert(0, "delta_beta", (tumour - normal).mean(axis=1))
    res["dmp"] = (res["fdr"] < c.FDR) & (res["delta_beta"].abs() >= c.MIN_DELTA_BETA)
    up = res["dmp"] & (res["delta_beta"] > 0)
    down = res["dmp"] & (res["delta_beta"] < 0)
    out["cpgs"] = {"tested": len(res), "fdr_only": int((res["fdr"] < c.FDR).sum()),
                   "hyper": int(up.sum()), "hypo": int(down.sum()), "prior_df": r["d0"]}
    plots.volcano(res, res["dmp"])
    anno.join(res)[res["dmp"]].sort_values("p").head(1000).to_csv(
        c.TABLES / "top_cpgs.csv", float_format="%.4g")
    log(f"CpGs called: {up.sum():,} hyper, {down.sum():,} hypo")

    order = ["Island", "Shore", "Shelf", "Open sea"]
    ctx = pd.DataFrame({"tested": anno["context"].value_counts(),
                        "hyper": up.groupby(anno["context"]).mean() * 100,
                        "hypo": down.groupby(anno["context"]).mean() * 100}).loc[order]
    ctx.to_csv(c.TABLES / "cpg_context.csv", float_format="%.3f")
    out["context_percent"] = ctx.to_dict("index")
    plots.context(ctx)

    # Regions
    dmrs, null = regions.call_dmrs(anno, tumour, normal)
    sig = dmrs[dmrs["fwer"] <= 0.05].reset_index(drop=True)
    out["regions"] = {"candidates": len(dmrs), "significant": len(sig),
                      "hyper": int((sig["direction"] == "hyper").sum()),
                      "hypo": int((sig["direction"] == "hypo").sum()),
                      "largest_null_area": float(null.max()),
                      "permutations_with_any_region": int((null > 0).sum())}
    log(f"regions: {len(sig):,} of {len(dmrs):,} candidates significant")
    means = np.array([np.r_[normal.iloc[i:j].mean(), tumour.iloc[i:j].mean()]
                      for i, j in zip(sig["i"][:30], sig["j"][:30])])
    labels = [f"{(g.split(';')[0] or 'no promoter')}  {ch}:{s:,}" for g, ch, s in
              zip(sig["promoter_genes"][:30], sig["chrom"], sig["start"])]
    plots.heatmap(means, labels, normal.shape[1])

    mk = markers_table(anno, res, dmrs, tumour)
    mk.to_csv(c.TABLES / "known_markers.csv", index=False, float_format="%.4g")
    log("known markers\n" + mk.to_string())

    # Pathways: genes with a promoter region gaining methylation
    prom = anno["promoter"].str.split(";").explode()
    counts = prom[prom != ""].value_counts()
    hyper = set(";".join(sig.loc[sig["direction"] == "hyper", "promoter_genes"]).split(";")) - {""}
    go, n_used = enrichment.enrich(hyper, counts, enrichment.load_go())
    go[go["fdr"] < c.FDR].to_csv(c.TABLES / "go_enrichment.csv", index=False, float_format="%.4g")
    out["go"] = {"hyper_promoter_genes": len(hyper), "annotated": n_used,
                 "terms_tested": len(go),
                 "terms_significant": int((go["fdr"] < c.FDR).sum())}
    log("GO\n" + go.head(12).to_string())

    # Expression
    rna = data.load_rna()
    ex, n_pair, n_tum = integrate.promoter_expression(dmrs, tumour, normal, rna)
    ex.to_csv(c.TABLES / "methylation_expression.csv", index=False, float_format="%.4g")
    hy = ex[ex["direction"] == "hyper"]
    out["expression"] = {"rna_pairs": n_pair, "tumours_correlated": n_tum,
                         "genes_tested": len(ex), "hyper_genes": len(hy),
                         "hyper_lower_expression": int(((hy["log2fc"] < 0) &
                                                        (hy["expr_fdr"] < c.FDR)).sum()),
                         "hyper_higher_expression": int(((hy["log2fc"] > 0) &
                                                         (hy["expr_fdr"] < c.FDR)).sum()),
                         "silencing_before_purity": int(ex["silenced_unadjusted"].sum()),
                         "silencing_pattern": int(ex["silenced"].sum())}
    panels = []
    for g in ex[ex["silenced"]].head(4).itertuples():
        d = dmrs[(dmrs["chrom"] == g.chrom) & (dmrs["start"] == g.start)].iloc[0]
        t = [p for p in tumour if p in rna["tumour"]]
        n = [p for p in normal if p in rna["normal"]]
        panels.append((g.gene, tumour.iloc[d.i:d.j][t].mean(), rna["tumour"].loc[g.gene, t],
                       normal.iloc[d.i:d.j][n].mean(), rna["normal"].loc[g.gene, n],
                       g.rho_adjusted))
    if panels:
        plots.expression(panels)
    log(f"expression: {out['expression']}")

    # Independent cohort
    geo, groups = data.load_geo(set(anno.index))
    out["geo_groups"] = groups.value_counts().to_dict()
    rep, _ = validate.replicate(sig, anno.index.to_numpy(), geo, groups)
    plots.replication(rep)
    all_d = {}
    is_n = groups.str.startswith("normal").to_numpy()
    shared = res.index.intersection(geo.index)
    for stage in ("adenoma", "cancer"):
        d = (geo.loc[shared, (groups == stage).to_numpy()].mean(axis=1) -
             geo.loc[shared, is_n].mean(axis=1))
        all_d[stage] = {
            "regions_measured": int(rep[f"{stage}_delta"].notna().sum()),
            "regions_replicated": int(rep[f"{stage}_replicated"].sum()),
            "regions_same_direction": int((np.sign(rep[f"{stage}_delta"]) ==
                                           np.sign(rep["delta_beta"])).sum()),
            "cpg_effect_correlation": float(np.corrcoef(d, res.loc[shared, "delta_beta"])[0, 1]),
            "same_direction_uncalled_cpgs": float(
                (np.sign(d) == np.sign(res.loc[shared, "delta_beta"]))[~res.loc[shared, "dmp"]]
                .mean())}
    out["replication"] = all_d
    out["negative_controls"] = validate.negative_controls(sig, anno.index.to_numpy(), geo, groups)
    log(f"negative controls: {out['negative_controls']}")
    rep.drop(columns=["i", "j"]).to_csv(c.TABLES / "regions.csv", index=False,
                                        float_format="%.4g")
    log(f"replication: {json.dumps(all_d)}")
    out["classifier"], _ = validate.classify(tumour, normal, geo, groups)
    log(f"classifier: {out['classifier']}")

    (c.RESULTS / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    log("done")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("step", choices=["download", "analyse", "all"])
    step = ap.parse_args().step
    if step in ("download", "all"):
        download.run()
    if step in ("analyse", "all"):
        analyse()


if __name__ == "__main__":
    main()
