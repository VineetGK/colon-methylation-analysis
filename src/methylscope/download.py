"""Download matched TCGA-COAD arrays and RNA-seq, GEO GSE48684 and probe annotation."""
import gzip
import hashlib
import time

import pandas as pd
import requests

from . import config as c

FIELDS = ["file_id", "file_name", "file_size", "md5sum", "cases.submitter_id",
          "cases.samples.sample_type", "cases.samples.submitter_id"]


def _query(data_type, extra):
    content = [{"op": "=", "content": {"field": f, "value": v}} for f, v in
               [("cases.project.project_id", "TCGA-COAD"), ("access", "open"),
                ("data_type", data_type), extra]]
    body = {"filters": {"op": "and", "content": content},
            "fields": ",".join(FIELDS), "size": 2000, "format": "JSON"}
    r = requests.post(f"{c.GDC}/files", json=body, timeout=120)
    r.raise_for_status()
    rows = []
    for h in r.json()["data"]["hits"]:
        case = h["cases"][0]
        sample = case["samples"][0]
        rows.append({"file_id": h["file_id"], "md5": h["md5sum"], "size": h["file_size"],
                     "patient": case["submitter_id"], "sample": sample["submitter_id"],
                     "type": sample["sample_type"]})
    return pd.DataFrame(rows)


def pair(df):
    """Keep one tumour and one normal file for each patient who has both."""
    df = df[df["type"].isin(["Primary Tumor", "Solid Tissue Normal"])].copy()
    df["group"] = df["type"].map({"Primary Tumor": "tumour", "Solid Tissue Normal": "normal"})
    df = df.sort_values(["patient", "group", "sample", "file_id"])
    df = df.drop_duplicates(["patient", "group"])
    both = df.groupby("patient")["group"].nunique().eq(2)
    return df[df["patient"].isin(both[both].index)].reset_index(drop=True)


def _md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url, dest, md5=None, tries=4):
    """Stream to a temporary name, verify, then rename, so partial files are never used."""
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    for attempt in range(1, tries + 1):
        try:
            with requests.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            if md5 and _md5(tmp) != md5:
                raise OSError(f"checksum mismatch for {dest.name}")
            if dest.suffix == ".gz":
                with gzip.open(tmp) as g:
                    while g.read(1 << 24):
                        pass
            tmp.replace(dest)
            return dest
        except (requests.RequestException, OSError, EOFError):
            if attempt == tries:
                raise
            time.sleep(5 * attempt)


def run():
    c.DATA.mkdir(parents=True, exist_ok=True)
    c.TABLES.mkdir(parents=True, exist_ok=True)
    meth = pair(_query("Methylation Beta Value",
                       ("platform", "Illumina Human Methylation 450")))
    rna = _query("Gene Expression Quantification",
                 ("analysis.workflow_type", "STAR - Counts"))
    # RNA must come from the same tissue sample as the array, not just the same patient.
    rna = rna[rna["sample"].isin(meth["sample"])]
    rna = rna.sort_values(["sample", "file_id"]).drop_duplicates("sample")
    rna = rna.merge(meth[["sample", "group"]], on="sample")
    sheet = pd.concat([meth.assign(assay="meth"), rna.assign(assay="rna")])
    sheet.to_csv(c.TABLES / "samples.csv", index=False)
    print(f"{meth.patient.nunique()} methylation pairs, {len(rna)} matching RNA-seq samples, "
          f"{sheet['size'].sum() / 1e6:.0f} MB from GDC", flush=True)

    for url, name in [(c.MANIFEST_URL, "manifest.tsv.gz"), (c.MASK_URL, "mask.tsv.gz"),
                      (c.ISLAND_URL, "islands.txt.gz"),
                      (c.GO_URL, "go-basic.obo"), (c.GOA_URL, "goa_human.gaf.gz")]:
        fetch(url, c.DATA / name)
    for i, row in enumerate(sheet.itertuples(), 1):
        fetch(f"{c.GDC}/data/{row.file_id}", c.DATA / row.assay / f"{row.sample}.tsv", row.md5)
        if i % 20 == 0:
            print(f"  GDC {i}/{len(sheet)}", flush=True)
    fetch(c.GEO_URL, c.DATA / "GSE48684.txt.gz")
    print("Downloads complete", flush=True)


if __name__ == "__main__":
    run()
