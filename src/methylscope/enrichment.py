"""Gene Ontology enrichment corrected for the number of CpGs per gene.

Genes with more promoter CpGs are more likely to be picked by chance. As in missMethyl, the
chance of selection is modelled from the CpG count and tested with Wallenius' noncentral
hypergeometric distribution.
"""
import gzip

import numpy as np
import pandas as pd
from scipy.stats import nchypergeom_wallenius

from . import config as c
from .stats import bh


def load_go(min_size=20, max_size=1000):
    """Biological-process gene sets, with annotations propagated to parent terms."""
    parents, names, term, live = {}, {}, None, False
    with open(c.DATA / "go-basic.obo", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("["):
                live, term = line == "[Term]", None
            elif live and line.startswith("id: "):
                term = line[4:]
                parents[term] = set()
            elif live and term and line.startswith("name: "):
                names[term] = line[6:]
            elif live and term and line.startswith("is_a: "):
                parents[term].add(line[6:16])
            elif live and term and line.startswith("relationship: part_of "):
                parents[term].add(line[22:32])
    cache = {}

    def ancestors(t):
        if t not in cache:
            cache[t] = {t}.union(*(ancestors(p) for p in parents.get(t, ())))
        return cache[t]

    sets = {}
    with gzip.open(c.DATA / "goa_human.gaf.gz", "rt", encoding="utf-8") as f:
        for line in f:
            if line.startswith("!"):
                continue
            x = line.split("\t")
            if x[8] == "P" and "NOT" not in x[3]:
                for t in ancestors(x[4]):
                    sets.setdefault(t, set()).add(x[2])
    return {t: (names.get(t, t), g) for t, g in sets.items() if min_size <= len(g) <= max_size}


def selection_bias(counts, selected, bins=20):
    """Smoothed, non-decreasing probability of selection given the CpG count of a gene."""
    from sklearn.isotonic import IsotonicRegression
    x = np.log2(counts)
    fit = IsotonicRegression(out_of_bounds="clip").fit(x, selected.astype(float))
    return np.maximum(fit.predict(x), 1 / (len(counts) + 1))


def enrich(selected, counts, sets, min_size=20):
    """`counts` maps every testable gene to its CpG count; `selected` is a subset of genes.

    Genes with no annotation at all are left out of the background. Keeping them would make
    every set look enriched, because they can never be members of one.
    """
    annotated = set().union(*(members for _, members in sets.values()))
    counts = counts[(counts > 0) & counts.index.isin(annotated)]
    genes = counts.index
    hit = genes.isin(selected)
    pwf = selection_bias(counts.to_numpy(), hit)
    where = {g: i for i, g in enumerate(genes)}
    total, k = len(genes), int(hit.sum())
    rows = []
    for term, (name, members) in sets.items():
        idx = np.fromiter((where[g] for g in members if g in where), int)
        if not min_size <= len(idx) < total:
            continue
        inside = pwf[idx].mean()
        outside = (pwf.sum() - pwf[idx].sum()) / (total - len(idx))
        x = int(hit[idx].sum())
        odds = inside / outside
        dist = nchypergeom_wallenius(total, len(idx), k, odds)
        # Sum the tail directly: 1 - cdf loses all precision for very small p-values.
        p = float(dist.pmf(np.arange(x, min(len(idx), k) + 1)).sum()) if x else 1.0
        rows.append({"term": term, "name": name, "genes": len(idx), "hits": x,
                     "expected": float(dist.mean()), "bias": odds, "p": min(max(p, 0), 1)})
    out = pd.DataFrame(rows)
    out["fdr"] = bh(out["p"])
    return out.sort_values("p").reset_index(drop=True), k
