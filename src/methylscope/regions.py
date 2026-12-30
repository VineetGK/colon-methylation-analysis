"""Differentially methylated regions, with significance from within-pair label swaps."""
import numpy as np
import pandas as pd

from . import config as c


def find_runs(chrom, pos, delta, threshold, max_gap, min_cpgs):
    """Runs of neighbouring CpGs that all change the same way by at least `threshold`.

    Inputs must be sorted by position. Returns start index, end index (exclusive) and area,
    the sum of |delta| over the run.
    """
    state = np.where(np.abs(delta) >= threshold, np.sign(delta), 0).astype("int8")
    new = np.ones(len(state), bool)
    new[1:] = (state[1:] != state[:-1]) | (chrom[1:] != chrom[:-1]) | (np.diff(pos) > max_gap)
    start = np.where(new)[0]
    end = np.append(start[1:], len(state))
    area = np.add.reduceat(np.abs(delta), start)
    keep = (state[start] != 0) & (end - start >= min_cpgs)
    return start[keep], end[keep], area[keep]


def call_dmrs(anno, tumour, normal, permutations=1000, seed=c.SEED, threshold=c.MIN_DELTA_BETA,
              max_gap=c.DMR_MAX_GAP, min_cpgs=c.DMR_MIN_CPGS):
    """Call regions and give each a family-wise error rate.

    Under the null, tumour and normal labels are exchangeable within a patient. Each
    permutation swaps them at random and records the largest region found anywhere.
    """
    d = (np.asarray(tumour, "float32") - np.asarray(normal, "float32"))
    n = (~np.isnan(d)).sum(axis=1).astype("float32")
    d0 = np.nan_to_num(d)
    chrom, pos = anno["chrom"].cat.codes.to_numpy(), anno["pos"].to_numpy()
    args = (threshold, max_gap, min_cpgs)
    delta = d0.sum(axis=1) / n
    s, e, area = find_runs(chrom, pos, delta, *args)

    rng = np.random.default_rng(seed)
    null = np.zeros(permutations)
    for lo in range(0, permutations, 25):
        k = min(25, permutations - lo)
        signs = rng.choice(np.array([-1, 1], "float32"), size=(d0.shape[1], k))
        flipped = (d0 @ signs) / n[:, None]
        for j in range(k):
            a = find_runs(chrom, pos, flipped[:, j], *args)[2]
            null[lo + j] = a.max() if len(a) else 0.0
    fwer = (1 + (null[None, :] >= area[:, None]).sum(axis=1)) / (permutations + 1)

    rows = []
    for i, j, a, q in zip(s, e, area, fwer):
        genes = sorted({g for x in anno["promoter"].iloc[i:j] for g in x.split(";") if g})
        rows.append({"chrom": str(anno["chrom"].iloc[i]), "start": int(pos[i]),
                     "end": int(pos[j - 1]) + 2, "n_cpgs": int(j - i),
                     "delta_beta": float(delta[i:j].mean()), "area": float(a), "fwer": q,
                     "direction": "hyper" if delta[i] > 0 else "hypo",
                     "context": anno["context"].iloc[i:j].mode()[0],
                     "promoter_genes": ";".join(genes), "i": int(i), "j": int(j)})
    out = pd.DataFrame(rows).sort_values("area", ascending=False).reset_index(drop=True)
    return out, null
