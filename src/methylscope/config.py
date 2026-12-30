"""Paths, data sources and analysis thresholds, all in one place."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("METHYLSCOPE_DATA", ROOT / "data"))
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"

GDC = "https://api.gdc.cancer.gov"
GEO_URL = ("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE48nnn/GSE48684/matrix/"
           "GSE48684_series_matrix.txt.gz")
_ANNO = "https://github.com/zhou-lab/InfiniumAnnotationV1/raw/main/Anno/HM450"
MANIFEST_URL = f"{_ANNO}/HM450.hg38.manifest.gencode.v36.tsv.gz"
MASK_URL = f"{_ANNO}/HM450.hg38.mask.tsv.gz"
GO_URL = "https://current.geneontology.org/ontology/go-basic.obo"
GOA_URL = "https://current.geneontology.org/annotations/goa_human.gaf.gz"
ISLAND_URL = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/cpgIslandExt.txt.gz"

MAX_MISSING = 0.10      # drop probes missing in more than this share of samples
FDR = 0.05
MIN_DELTA_BETA = 0.20   # smallest mean paired difference called a DMP
DMR_MAX_GAP = 1000      # bp between neighbouring CpGs in one region
DMR_MIN_CPGS = 3
TSS_WINDOW = 1500       # bp from a transcription start site counted as promoter
SEED = 7

# Literature markers of colorectal cancer methylation, fixed before the analysis ran.
MARKERS = ["SEPTIN9", "VIM", "NDRG4", "BMP3", "SFRP2", "SDC2", "TFPI2", "MLH1"]
