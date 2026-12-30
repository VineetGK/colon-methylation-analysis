"""Figures. Colours: blue = less methylated, red = more methylated, gray = unchanged."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from . import config as c

INK, MUTED, GRID, GRAY = "#191919", "#666666", "#e6e6e6", "#c9c9c9"
BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#ec4647"
DIVERGING = LinearSegmentedColormap.from_list("d", [BLUE, "#efefef", RED])

plt.rcParams.update({
    "font.size": 10, "font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK,
    "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 160})


def _save(fig, name):
    c.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(c.FIGURES / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def pca(coords, explained, group):
    fig, ax = plt.subplots(figsize=(6, 4.6))
    for g, col, label in (("normal", BLUE, "Normal"), ("tumour", ORANGE, "Tumour")):
        m = group == g
        ax.scatter(coords[m, 0], coords[m, 1], s=48, color=col, edgecolor="white", lw=1,
                   label=f"{label} (n={m.sum()})")
    ax.set(xlabel=f"PC1 ({explained[0]:.0%} of variance)",
           ylabel=f"PC2 ({explained[1]:.0%} of variance)",
           title="Methylation profiles of matched colon samples")
    ax.legend()
    _save(fig, "1_pca")


def volcano(res, sig):
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    y = -np.log10(np.maximum(res["fdr"], 1e-300))
    up, down = sig & (res["delta_beta"] > 0), sig & (res["delta_beta"] < 0)
    for m, col, label in ((~sig, GRAY, "Not called"), (down, BLUE, "Less methylated"),
                          (up, RED, "More methylated")):
        ax.scatter(res["delta_beta"][m], y[m], s=2, color=col, alpha=0.5, lw=0, rasterized=True,
                   label=f"{label} ({m.sum():,})")
    ax.set(xlabel="Mean paired difference in beta (tumour − normal)", ylabel="−log10 FDR",
           title="Differential methylation at single CpGs")
    ax.set_ylim(0)
    ax.legend(markerscale=5, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3,
              handletextpad=0.2, columnspacing=1.2)
    _save(fig, "2_volcano")


def context(table):
    """`table`: rows are contexts; columns 'hyper' and 'hypo' give % of tested CpGs called."""
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    y = np.arange(len(table))
    for off, col, colr, label in ((-0.19, "hyper", RED, "More methylated in tumour"),
                                  (0.19, "hypo", BLUE, "Less methylated in tumour")):
        ax.barh(y + off, table[col], height=0.34, color=colr, label=label)
        for yi, v in zip(y, table[col]):
            ax.text(v, yi + off, f" {v:.1f}%", va="center", color=INK, fontsize=9)
    ax.set_yticks(y, table.index)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="Share of tested CpGs called (%)", title="Where the changes fall")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.18), ncol=2)
    _save(fig, "3_cpg_context")


def heatmap(matrix, labels, n_normal):
    """Rows are regions; columns are samples, normals first."""
    fig, ax = plt.subplots(figsize=(7.6, 7))
    cmap = LinearSegmentedColormap.from_list("s", ["#f4f9ff", "#84b9f3", "#257de0", "#0e3d7e"])
    im = ax.imshow(matrix, aspect="auto", cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
    ax.axvline(n_normal - 0.5, color="white", lw=4)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    ax.set_xticks([n_normal / 2 - 0.5, n_normal + (matrix.shape[1] - n_normal) / 2 - 0.5],
                  ["Normal", "Tumour"])
    ax.tick_params(length=0)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Top differentially methylated regions")
    fig.colorbar(im, ax=ax, shrink=0.5, pad=0.02, label="Mean beta").outline.set_visible(False)
    _save(fig, "4_dmr_heatmap")


def expression(panels):
    """`panels`: list of (gene, tumour beta, tumour expr, normal beta, normal expr, rho)."""
    fig, axes = plt.subplots(2, 2, figsize=(8, 6.6))
    for ax, (gene, tb, te, nb, ne, rho) in zip(axes.flat, panels):
        ax.scatter(nb, ne, s=36, color=BLUE, edgecolor="white", lw=0.8, label="Normal")
        ax.scatter(tb, te, s=36, color=ORANGE, edgecolor="white", lw=0.8, label="Tumour")
        ax.set_title(f"{gene}   adjusted ρ = {rho:.2f} in tumours")
        ax.set_xlim(0, 1)
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    fig.supxlabel("Mean promoter methylation (beta)", fontsize=10)
    fig.supylabel("Expression, log2(TPM + 1)", fontsize=10)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=2, bbox_to_anchor=(0.98, 1.02))
    fig.tight_layout()
    _save(fig, "5_methylation_vs_expression")


def replication(rep):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4), sharex=True, sharey=True)
    for ax, stage, title in zip(axes, ("adenoma", "cancer"), ("Adenoma", "Cancer")):
        ok = rep[f"{stage}_replicated"].astype(bool)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.axvline(0, color=MUTED, lw=0.8)
        for m, col, label in ((~ok, GRAY, "Not replicated"), (ok, AQUA, "Replicated")):
            ax.scatter(rep["delta_beta"][m], rep[f"{stage}_delta"][m], s=10, color=col, lw=0,
                       alpha=0.6, label=f"{label} ({m.sum():,})")
        ax.set(title=f"{title} vs normal, GSE48684", xlabel="Region change in TCGA (Δ beta)")
        ax.legend(markerscale=2, loc="upper left", handletextpad=0.2)
    axes[0].set_ylabel("Region change in GEO (Δ beta)")
    fig.tight_layout()
    _save(fig, "6_replication")
