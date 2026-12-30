"""Load raw files into filtered, position-sorted matrices."""
import gzip
import io

import numpy as np
import pandas as pd

from . import config as c

AUTOSOMES = [f"chr{i}" for i in range(1, 23)]


def island_context(chrom, pos, islands):
    """Label each CpG as Island, Shore (within 2 kb), Shelf (2-4 kb) or Open sea."""
    out = np.full(len(pos), "Open sea", dtype=object)
    chrom, pos = np.asarray(chrom), np.asarray(pos)
    for ch in np.unique(chrom):
        isl = islands[islands["chrom"] == ch].sort_values("start")
        if isl.empty:
            continue
        s, e = isl["start"].to_numpy(), isl["end"].to_numpy()
        idx = np.where(chrom == ch)[0]
        p = pos[idx]
        i = np.searchsorted(s, p, side="right")
        left = np.where(i > 0, np.maximum(p - e[np.maximum(i - 1, 0)] + 1, 0), 10**9)
        right = np.where(i < len(s), s[np.minimum(i, len(s) - 1)] - p, 10**9)
        d = np.minimum(left, right)
        out[idx] = np.select([d <= 0, d <= 2000, d <= 4000],
                             ["Island", "Shore", "Shelf"], "Open sea")
    return out


def promoter_genes(names, dists, window=c.TSS_WINDOW):
    """Genes with a transcription start site within `window` bp of the probe."""
    if not isinstance(names, str) or not isinstance(dists, str):
        return ""
    hits = {g for g, d in zip(names.split(";"), dists.split(";")) if abs(int(d)) <= window}
    return ";".join(sorted(hits))


def load_annotation():
    man = pd.read_csv(c.DATA / "manifest.tsv.gz", sep="\t", dtype=str,
                      usecols=["CpG_chrm", "CpG_beg", "probeID", "geneNames", "distToTSS"])
    mask = pd.read_csv(c.DATA / "mask.tsv.gz", sep="\t", usecols=["Probe_ID", "M_general"])
    masked = set(mask.loc[mask["M_general"].astype(str).str.upper() == "TRUE", "Probe_ID"])
    steps = {"on_array": len(man)}
    man = man[man["probeID"].str.startswith("cg")]
    steps["cpg_probes"] = len(man)
    man = man[~man["probeID"].isin(masked)]
    steps["not_masked"] = len(man)
    man = man[man["CpG_chrm"].isin(AUTOSOMES)].copy()
    steps["autosomal"] = len(man)
    man["pos"] = man["CpG_beg"].astype(int)
    man["chrom"] = pd.Categorical(man["CpG_chrm"], AUTOSOMES, ordered=True)
    isl = pd.read_csv(c.DATA / "islands.txt.gz", sep="\t", header=None, usecols=[1, 2, 3],
                      names=["chrom", "start", "end"])
    man["context"] = island_context(man["chrom"].astype(str), man["pos"], isl)
    man["promoter"] = [promoter_genes(g, d) for g, d in zip(man["geneNames"], man["distToTSS"])]
    man = man.drop_duplicates("probeID").sort_values(["chrom", "pos"]).set_index("probeID")
    return man[["chrom", "pos", "context", "promoter"]], steps


def load_tcga():
    """Return annotation plus tumour and normal beta matrices with matching patient columns."""
    anno, steps = load_annotation()
    sheet = pd.read_csv(c.TABLES / "samples.csv")
    sheet = sheet[sheet["assay"] == "meth"]
    cols = {}
    for r in sheet.itertuples():
        s = pd.read_csv(c.DATA / "meth" / f"{r.sample}.tsv", sep="\t", header=None,
                        index_col=0, names=["probe", "beta"], dtype={"beta": "float32"})["beta"]
        cols[(r.group, r.patient)] = s.reindex(anno.index)
    beta = pd.DataFrame(cols)
    keep = beta.isna().mean(axis=1) <= c.MAX_MISSING
    steps["low_missing"] = int(keep.sum())
    beta, anno = beta[keep], anno[keep]
    patients = sorted(sheet["patient"].unique())
    return anno, beta["tumour"][patients], beta["normal"][patients], steps


def load_rna():
    """log2(TPM + 1) for protein-coding genes; columns are (group, patient)."""
    sheet = pd.read_csv(c.TABLES / "samples.csv")
    sheet = sheet[sheet["assay"] == "rna"]
    cols = {}
    for r in sheet.itertuples():
        d = pd.read_csv(c.DATA / "rna" / f"{r.sample}.tsv", sep="\t", comment="#",
                        usecols=["gene_name", "gene_type", "tpm_unstranded"])
        d = d[d["gene_type"] == "protein_coding"]
        cols[(r.group, r.patient)] = d.groupby("gene_name")["tpm_unstranded"].sum()
    return np.log2(pd.DataFrame(cols) + 1)


def load_geo(probes):
    """GSE48684 beta values for `probes`, and the tissue group of each sample."""
    path = c.DATA / "GSE48684.txt.gz"
    skip, groups, ids = 0, None, None
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for n, line in enumerate(f):
            if line.startswith("!Sample_characteristics_ch1") and "disease status" in line:
                groups = [x.strip('"').split(": ", 1)[1] for x in line.rstrip("\n").split("\t")[1:]]
            if line.startswith("!series_matrix_table_begin"):
                skip = n + 1
                ids = next(f).rstrip("\n").replace('"', "").split("\t")[1:]
                break
    types = {i: "float32" for i in ids}
    parts = []
    for chunk in pd.read_csv(path, sep="\t", skiprows=skip, index_col=0, comment="!",
                             dtype=types, chunksize=100_000):
        parts.append(chunk[chunk.index.isin(probes)])
    return pd.concat(parts), pd.Series(groups, index=ids, name="group")
