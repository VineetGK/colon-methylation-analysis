import numpy as np
import pandas as pd
import pytest
from scipy import stats as st
from scipy.special import polygamma

from methylscope import data, enrichment, integrate, regions, stats
from methylscope.download import pair


def test_bh_matches_scipy_and_keeps_nan():
    p = np.random.default_rng(0).uniform(size=200)
    assert np.allclose(stats.bh(p), st.false_discovery_control(p))
    assert np.isnan(stats.bh([0.01, np.nan])[1])


def test_trigamma_inverse():
    for y in (0.3, 2.0, 40.0):
        assert stats.trigamma_inverse(polygamma(1, y)) == pytest.approx(y, rel=1e-6)


def test_prior_is_recovered_and_null_p_values_are_uniform():
    rng = np.random.default_rng(1)
    n, d0, s02 = 60_000, 6.0, 0.25
    sd = np.sqrt(d0 * s02 / rng.chisquare(d0, n))
    d = rng.normal(0, sd[:, None], (n, 10))
    r = stats.moderated_paired(d, np.zeros_like(d))
    assert r["d0"] == pytest.approx(d0, rel=0.1)
    assert r["s02"] == pytest.approx(s02, rel=0.1)
    assert (r["p"] < 0.05).mean() == pytest.approx(0.05, abs=0.004)
    assert (r["p"] < 0.001).mean() == pytest.approx(0.001, abs=0.0005)


def test_runs_split_on_gap_chromosome_and_sign():
    chrom = np.array([0] * 10 + [1] * 3)
    pos = np.array([0, 100, 200, 5000, 5100, 5200, 5300, 5400, 5500, 5600, 5700, 5800, 5900])
    delta = np.array([.3, .3, .3, .3, .3, .3, -.3, -.3, -.3, .1, .3, .3, .3])
    s, e, a = regions.find_runs(chrom, pos, delta, 0.2, 1000, 3)
    assert list(zip(s, e)) == [(0, 3), (3, 6), (6, 9), (10, 13)]
    assert np.allclose(a, 0.9)


def _toy(effect, seed=3, n=4000, k=20):
    rng = np.random.default_rng(seed)
    anno = pd.DataFrame({"chrom": pd.Categorical(["chr1"] * n, data.AUTOSOMES, ordered=True),
                         "pos": np.arange(n) * 200, "context": "Island", "promoter": ""})
    normal = rng.normal(0.4, 0.1, (n, k))
    tumour = rng.normal(0.4, 0.1, (n, k))
    tumour[1000:1010] += effect
    return anno, tumour, normal


def test_dmr_found_when_present():
    d, _ = regions.call_dmrs(*_toy(0.4), permutations=100)
    top = d.iloc[0]
    assert top["fwer"] < 0.05 and top["i"] == 1000 and top["j"] == 1010


def test_dmr_family_wise_error_is_controlled():
    hits = 0
    for seed in range(40):
        a, t, n = _toy(0.0, seed=seed, n=1500, k=8)
        s = regions.find_runs(a["chrom"].cat.codes.to_numpy(), a["pos"].to_numpy(),
                              (t - n).mean(axis=1), 0.03, 1000, 3)
        assert len(s[0])
        d, _ = regions.call_dmrs(a, t, n, permutations=60, seed=seed, threshold=0.03)
        hits += d["fwer"].min() <= 0.05
    assert hits <= 6


def test_island_context():
    isl = pd.DataFrame({"chrom": ["chr1"], "start": [10_000], "end": [11_000]})
    pos = [10_000, 10_999, 11_500, 14_000, 20_000, 9_000, 7_000]
    got = data.island_context(["chr1"] * 7, pos, isl)
    assert list(got) == ["Island", "Island", "Shore", "Shelf", "Open sea", "Shore", "Shelf"]


def test_promoter_genes():
    assert data.promoter_genes("A;A;B", "2000;-100;1501") == "A"
    assert data.promoter_genes(np.nan, np.nan) == ""


def test_enrichment_corrects_cpg_count_bias():
    rng = np.random.default_rng(4)
    genes = [f"g{i}" for i in range(4000)]
    counts = pd.Series(np.repeat([2, 40], 2000), index=genes)
    prob = np.where(counts == 40, 0.3, 0.02)
    selected = set(np.array(genes)[rng.uniform(size=4000) < prob])
    big = set(rng.choice(genes[2000:], 200, replace=False))
    real = set(rng.choice(sorted(selected), 60, replace=False)) | set(genes[:40])
    sets = {"all": ("all", set(genes)), "bias": ("bias", big), "real": ("real", real)}
    counts["unannotated"] = 40
    out, used = enrichment.enrich(selected | {"unannotated"}, counts, sets)
    assert used == len(selected)
    out = out.set_index("term")
    assert out.loc["bias", "p"] > 0.01      # only looks enriched because its genes are CpG-rich
    assert 0 < out.loc["real", "p"] < 1e-6


def test_partial_spearman_removes_a_shared_driver():
    rng = np.random.default_rng(5)
    purity = rng.normal(size=400)
    x, y = purity + rng.normal(size=400), -purity + rng.normal(size=400)
    assert st.spearmanr(x, y)[0] < -0.3
    assert abs(integrate.partial_spearman(x, y, [purity])[0]) < 0.12
    assert integrate.partial_spearman(x, -x + rng.normal(size=400), [purity])[1] < 1e-6


def test_pairing_keeps_one_file_per_group():
    df = pd.DataFrame({"patient": ["a", "a", "a", "b"], "sample": ["a1", "a2", "a3", "b1"],
                       "file_id": list("wxyz"),
                       "type": ["Primary Tumor", "Primary Tumor", "Solid Tissue Normal",
                                "Primary Tumor"]})
    assert list(pair(df)["sample"]) == ["a3", "a1"]
