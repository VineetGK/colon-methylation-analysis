# MethylScope

DNA methylation changes in colon cancer, found in matched TCGA samples and tested in an independent GEO cohort.

**Question:** which genomic regions are abnormally methylated in colon tumours, and do those changes track with gene silencing?

## Findings

| | Result |
|---|---|
| Samples | 38 patients, each with a tumour and a normal colon sample (Illumina 450K) |
| CpGs tested | 394,278 after filtering |
| CpGs called (FDR < 0.05 and beta change ≥ 0.2) | 41,142: 19,325 gain methylation, 21,817 lose it |
| Regions called (family-wise error ≤ 0.05) | 1,608: 1,454 gain, 154 lose |
| Regions replicated in GSE48684 cancers | 1,608 of 1,608 |
| Regions replicated in GSE48684 adenomas | 1,601 of 1,608 |
| Genes with a silencing pattern | 38 of 471 tested, after adjusting for tumour purity |

**1. Gains and losses happen in different places.** CpG islands mostly gain methylation (10.3% of tested CpGs, against 0.4% that lose it). Open-sea CpGs mostly lose it (11.4% against 0.9%). This is the expected cancer pattern.

![Where the changes fall](results/figures/3_cpg_context.png)

**2. The changes are already present in adenomas.** Almost every region also differs between benign adenomas and normal tissue, so these changes appear before cancer does.

![Replication](results/figures/6_replication.png)

**3. Most promoter methylation does not come with clear silencing.** Of 471 expressed genes whose promoter gains methylation, 225 have lower expression in tumours and 88 have higher expression. Within tumours, 117 genes looked silenced, but only 38 still did after adjusting for immune and stromal content. They include *CHFR* and 14 zinc-finger genes on chromosome 19.

![Methylation and expression](results/figures/5_methylation_vs_expression.png)

**4. Affected genes are mostly developmental.** Neuron differentiation and synaptic signalling are the top pathways, after correcting for the number of CpGs per gene. Many affected genes are already off in normal colon: 58% of the protein-coding ones have a median TPM below 1, against 34% of all protein-coding genes. That fits with finding 3.

### Check against known markers

These genes were chosen from the literature before the analysis was run.

| Gene | Mean promoter change (beta) | CpGs called | Best region FWER |
|---|---|---|---|
| *SDC2* | +0.41 | 12 of 12 | 0.001 |
| *SFRP2* | +0.39 | 19 of 19 | 0.001 |
| *TFPI2* | +0.37 | 10 of 10 | 0.001 |
| *NDRG4* | +0.27 | 14 of 19 | 0.001 |
| *BMP3* | +0.25 | 7 of 9 | 0.052 (just misses) |
| *VIM* | +0.18 | 6 of 14 | 0.021 |
| *SEPTIN9* | +0.15 | 11 of 27 | 0.001 |
| *MLH1* | +0.07 | 0 of 29 | none |

*MLH1* is expected to be methylated in only a subset of tumours. Its mean promoter beta is above 0.3 in 5 of 38.

## Methods

1. **Data.** TCGA-COAD beta values (SeSAMe) and RNA-seq (STAR) from the GDC, and GSE48684 (41 normal, 42 adenoma, 64 cancer) from GEO.
2. **Filtering.** Removed non-CpG, SNP-affected, cross-reactive and sex-chromosome probes, and probes missing in more than 10% of samples.
3. **Single CpGs.** Moderated paired t-test on M-values, using the limma empirical Bayes model written in Python. Pairing removes differences between patients such as age and sex.
4. **Regions.** Runs of at least 3 CpGs, no more than 1 kb apart, that all change the same way by at least 0.2. Significance comes from 1,000 random swaps of tumour and normal labels within patients.
5. **Pathways.** Gene Ontology enrichment with a Wallenius test that corrects for CpGs per gene, the approach used by missMethyl.
6. **Expression.** Tumour against normal in 19 pairs with RNA-seq. Spearman correlation in the 38 tumours alone, before and after adjusting for immune and stromal marker genes.
7. **Replication.** Welch t-test on region means in GSE48684, FDR < 0.05 and the same direction.

**Is the replication too good?** With shuffled sample labels, 0% of regions replicate. With unrelated probes in place of each region, 33% do, because methylation shifts across much of the genome in cancer. That 33%, not zero, is the fair baseline for the 100% seen here.

**Classifier.** An elastic-net model trained only on TCGA separates GSE48684 cancers from normals with AUC 0.99 (balanced accuracy 0.92), and adenomas from normals with AUC 0.99 (0.94). Tissue samples this different are easy to separate, so this says nothing about performance as a blood or stool test.

## Limitations

- Bulk tissue mixes cell types. The purity adjustment uses 12 marker genes and is only approximate.
- The purity adjustment and the negative controls were added after seeing the first results.
- Methylation and expression are correlated here. That does not show that one causes the other.
- GSE48684 was already normalised and batch-corrected by its authors, which can exaggerate group differences. It could not be reprocessed the same way as TCGA.
- 450K arrays cover about 2% of the CpGs in the genome and favour promoters and islands.
- The statistics are Python versions of established R methods. They pass simulation tests, but were not compared directly with limma or missMethyl output.

## Run it

Needs [uv](https://docs.astral.sh/uv/) and about 2 GB of disk space. The download is about 1.6 GB.

```
uv sync
uv run methylscope all
uv run pytest
```

`methylscope download` and `methylscope analyse` run the two halves separately. On Windows, clone into a short path such as `C:\code`, because long paths can break the Python environment.

## Layout

- `src/methylscope/`: the pipeline. Thresholds and data sources are in `config.py`.
- `results/figures/`, `results/tables/`: outputs. `summary.json` holds the headline numbers.
- `tests/`: checks on simulated data with known answers.

## Data credits

- The Cancer Genome Atlas (TCGA-COAD), via the NCI Genomic Data Commons
- Luo et al., *Gastroenterology* 2014 (GEO GSE48684)
- Probe annotation: Zhou et al., *Nucleic Acids Research* 2017
- UCSC Genome Browser (CpG islands) and the Gene Ontology
