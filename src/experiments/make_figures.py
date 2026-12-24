r"""
make_figures.py
===============
Regenerate every manuscript figure from saved pipeline results.

  fig1_stat_tests.pdf               Figure 1  (Nemenyi p-values, Exp. 1 | paired d_z, Exp. 2)
  fig3_pareto.pdf                   Figure 2  (mean test R^2 vs CoV(R^2), Exp. 2)
  feature_agreement_matrix.pdf      Figure 3  (descriptors selected by >= 2 methods)
  full_feature_agreement_matrix.pdf Figure 4  (all descriptors selected by >= 1 method)

Inputs (repository layout)
--------------------------
  results/experiment1/nemenyi_matrix_r2.csv
  results/experiment1/feature_scores/{dc,mi,mic,xi}_scores.csv
  results/stability/cohens_d_matrix_r2.csv
  results/stability/aggregated_summary.csv

Outputs
-------
  results/figures_tables/<name>.pdf and .png, with the PDFs also copied to the
  repository root for \includegraphics.

Run from the repository root:
  python src/experiments/make_figures.py

Print sizes
-----------
Each figure is drawn at the exact width at which Ksaai.tex includes it, for a
6.0 in text block, so font sizes below are the printed sizes. Labels are at
least 9 pt. If a width in \includegraphics
changes, change the matching FIG*_W constant here.

  Figure 1      width=\columnwidth        6.00 in
  Figure 2      width=0.75\linewidth      4.50 in
  Figures 3, 4  width=0.78\columnwidth    4.68 in

Titles are left to the LaTeX captions. Only the panel names of Figure 1 are
drawn inside the figure.
"""

import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize
import numpy as np
import pandas as pd

# ── paths ────────────────────────────────────────────────────────────────────
R      = Path("results")
EXP1   = R / "experiment1"
STAB   = R / "stability"
SCORES = EXP1 / "feature_scores"
OUT    = R / "figures_tables"
OUT.mkdir(parents=True, exist_ok=True)

# ── constants ────────────────────────────────────────────────────────────────
METHODS      = ["DC", "MI", "MIC", "XI"]
METHOD_LABEL = {"DC": "DC", "MI": "MI", "MIC": "MIC", "XI": r"$\xi_n$"}
METHOD_COLOR = {"DC": "#d62728", "MI": "#1f77b4", "MIC": "#9467bd", "XI": "#2ca02c"}
METHOD_MARK  = {"DC": "o", "MI": "s", "MIC": "^", "XI": "D"}

N_FEATURES = 81
THRESHOLD  = 0.20     # retention level for the agreement figures
# Same floor rule as config.yaml (n_top_features: 16) and stability_30reps.py
N_SELECT   = int(np.floor(N_FEATURES * THRESHOLD))

FONT_BODY, FONT_MIN = 10, 9          # printed points
TEXT_W    = 6.0                      # text width, inches
FIG1_W    = 1.00 * TEXT_W
FIG2_W    = 0.75 * TEXT_W
FIG34_W   = 0.78 * TEXT_W
ROW_H     = 0.165                    # inches per descriptor row, Figures 3 and 4

plt.rcParams.update({
    "font.family":      "STIXGeneral",   # Times-like, ships with matplotlib
    "mathtext.fontset": "stix",
    "font.size":        FONT_BODY,
    "axes.titlesize":   FONT_BODY,
    "axes.labelsize":   FONT_BODY,
    "xtick.labelsize":  FONT_MIN,
    "ytick.labelsize":  FONT_MIN,
    "axes.linewidth":   0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "figure.dpi":       150,
    "savefig.dpi":      300,
    "savefig.bbox":     "standard",      # keep the exact size, so nothing rescales
    "pdf.fonttype":     42,              # embed TrueType, not Type 3
    "axes.facecolor":   "white",
    "figure.facecolor": "white",
})


# ── helpers ──────────────────────────────────────────────────────────────────
def load_csv(path, **kw):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    return pd.read_csv(path, **kw)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    shutil.copy(OUT / f"{name}.pdf", Path(f"{name}.pdf"))
    print(f"  wrote {OUT / name}.pdf (copied to repo root)")


def text_color(rgba):
    """Black or white, whichever contrasts more with the cell colour (WCAG)."""
    c = np.asarray(rgba[:3], dtype=float)
    lin = np.where(c <= 0.03928, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    lum = float(lin @ [0.2126, 0.7152, 0.0722])
    return "white" if 1.05 / (lum + 0.05) >= (lum + 0.05) / 0.05 else "black"


def draw_triangle(ax, values, cmap, norm, fmt):
    """Annotated lower triangle: rows MI, MIC, xi_n against columns DC, MI, MIC."""
    rows, cols = METHODS[1:], METHODS[:-1]
    im = ax.imshow(np.ma.masked_invalid(values), cmap=cmap, norm=norm, aspect="equal")
    for i in range(len(rows)):
        for j in range(len(cols)):
            v = values[i, j]
            if np.isfinite(v):
                ax.text(j, i, fmt(v), ha="center", va="center",
                        fontsize=FONT_BODY, color=text_color(cmap(norm(v))))
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([METHOD_LABEL[m] for m in cols])
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([METHOD_LABEL[m] for m in rows])
    ax.tick_params(length=0, labelsize=FONT_BODY)
    ax.spines[:].set_visible(False)
    ax.set_xticks(np.arange(0.5, len(cols) - 1), minor=True)
    ax.set_yticks(np.arange(0.5, len(rows) - 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    return im


# ════════════════════════════════════════════════════════════════════════════
# Figure 1: Nemenyi p-values (Exp. 1) and paired Cohen's d_z (Exp. 2)
# ════════════════════════════════════════════════════════════════════════════
def fig1_stat_tests():
    nem = load_csv(EXP1 / "nemenyi_matrix_r2.csv", index_col=0)
    dz  = load_csv(STAB / "cohens_d_matrix_r2.csv", index_col=0)

    rows, cols = METHODS[1:], METHODS[:-1]
    # The first row and last column of the 4 x 4 matrices hold no comparison.
    keep = np.tril(np.ones((len(rows), len(cols)), dtype=bool))

    fig, axes = plt.subplots(1, 2, figsize=(FIG1_W, 2.55), layout="constrained")

    # panel (a): Nemenyi adjusted p, three discrete bins
    ax = axes[0]
    nem_arr = np.where(keep, nem.loc[rows, cols].values.astype(float), np.nan)
    cmap_a = ListedColormap(["#67000d", "#cb181d", "#d9d9d9"])
    cmap_a.set_bad("white")
    norm_a = BoundaryNorm([0.0, 0.01, 0.05, 1.0], cmap_a.N)
    im_a = draw_triangle(ax, nem_arr, cmap_a, norm_a,
                         lambda v: "<0.001" if v < 0.001 else f"{v:.3f}")
    ax.set_title("(a) Nemenyi adjusted $p$", loc="left")
    cb = fig.colorbar(im_a, ax=ax, shrink=0.9, ticks=[0.005, 0.03, 0.525],
                      spacing="uniform")
    cb.ax.set_yticklabels(["<0.01", "0.01–0.05", "≥0.05"])
    cb.minorticks_off()
    cb.ax.tick_params(which="both", length=0)
    cb.outline.set_visible(False)

    # panel (b): paired d_z, column method minus row method
    ax = axes[1]
    dz_arr = np.where(keep, -dz.loc[rows, cols].values.astype(float), np.nan)
    # start above white so the near-zero MI-MIC cell stays visible
    cmap_b = ListedColormap(plt.get_cmap("Blues")(np.linspace(0.12, 1.0, 256)))
    cmap_b.set_bad("white")
    norm_b = Normalize(0, 15)
    im_b = draw_triangle(ax, dz_arr, cmap_b, norm_b, lambda v: f"{v:.2f}")
    ax.set_title("(b) Paired $d_z$", loc="left")
    cb = fig.colorbar(im_b, ax=ax, shrink=0.9, ticks=[0, 5, 10, 15])
    cb.set_label("$d_z$")
    cb.outline.set_visible(False)

    save(fig, "fig1_stat_tests")


# ════════════════════════════════════════════════════════════════════════════
# Figure 2: accuracy-variability plane (Exp. 2)
# ════════════════════════════════════════════════════════════════════════════
def fig2_accuracy_variability():
    df = load_csv(STAB / "aggregated_summary.csv").set_index("method")

    fig, ax = plt.subplots(figsize=(FIG2_W, 3.1), layout="constrained")
    for m in METHODS:
        row = df.loc[m]
        ax.errorbar(row["r2_mean"], row["cov_r2_pct"], xerr=row["r2_std"],
                    fmt=METHOD_MARK[m], color=METHOD_COLOR[m], markersize=6,
                    capsize=3, elinewidth=1.2)
        ax.annotate(METHOD_LABEL[m], (row["r2_mean"], row["cov_r2_pct"]),
                    textcoords="offset points", xytext=(0, 7),
                    ha="center", fontsize=FONT_BODY)

    ax.set_xlim(0.825, 0.925)
    ax.set_ylim(0.55, 0.95)
    ax.set_xticks([0.84, 0.86, 0.88, 0.90, 0.92])
    ax.set_yticks([0.6, 0.7, 0.8, 0.9])
    ax.set_xlabel("Mean test $R^2$")
    ax.set_ylabel("CoV of test $R^2$ (%)")
    ax.grid(True, color="#dddddd", linewidth=0.5)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "fig3_pareto")   # filename kept for \includegraphics{fig3_pareto}


# ════════════════════════════════════════════════════════════════════════════
# Figures 3 and 4: feature selection agreement matrices
# ════════════════════════════════════════════════════════════════════════════
def load_selected(method):
    # experiment1_48configs.py writes DC_scores.csv etc.; accept either case
    path = SCORES / f"{method}_scores.csv"
    if not path.exists():
        path = SCORES / f"{method.lower()}_scores.csv"
    df = load_csv(path)
    feat_col, score_col = df.columns[0], df.columns[1]
    return set(df.nlargest(N_SELECT, score_col)[feat_col])


def draw_agreement(features, selected, counts, n_multi, name):
    n = len(features)
    fig, ax = plt.subplots(figsize=(FIG34_W, n * ROW_H + 0.35),
                           layout="constrained")

    for r, f in enumerate(features):
        for c, m in enumerate(METHODS):
            ax.add_patch(plt.Rectangle(
                (c - 0.5, r - 0.5), 1, 1, edgecolor="white", lw=0.8,
                facecolor="#2166ac" if f in selected[m] else "#ededed"))

    if n > n_multi:   # divider between >=2-method and single-method rows
        ax.axhline(n_multi - 0.5, color="black", lw=1.2, ls="--")

    ax.set_xlim(-0.5, len(METHODS) - 0.5)
    ax.set_ylim(n - 0.5, -0.5)            # first row at the top
    ax.set_xticks(range(len(METHODS)))
    ax.set_xticklabels([METHOD_LABEL[m] for m in METHODS], fontsize=FONT_BODY)
    ax.set_yticks(range(n))
    ax.set_yticklabels(features)

    ax2 = ax.twinx()
    ax2.set_ylim(n - 0.5, -0.5)
    ax2.set_yticks(range(n))
    ax2.set_yticklabels([str(counts[f]) for f in features])
    ax2.set_ylabel("Number of methods")

    for a in (ax, ax2):
        a.tick_params(length=0)
        a.spines[:].set_visible(False)

    save(fig, name)


def fig3_fig4_agreement():
    selected = {m: load_selected(m) for m in METHODS}
    union = set().union(*selected.values())
    counts = {f: sum(f in selected[m] for m in METHODS) for f in union}

    multi = sorted((f for f in union if counts[f] >= 2),
                   key=lambda f: (-counts[f], f))
    single = sorted((f for f in union if counts[f] == 1),
                    key=lambda f: ([m for m in METHODS if f in selected[m]][0], f))
    xi_only = selected["XI"] - selected["DC"] - selected["MI"] - selected["MIC"]

    print(f"  {N_SELECT} features per method | union {len(union)} | "
          f">=2 methods {len(multi)} | single {len(single)} | "
          f"xi-exclusive {len(xi_only)}")

    draw_agreement(multi, selected, counts, len(multi),
                   "feature_agreement_matrix")
    draw_agreement(multi + single, selected, counts, len(multi),
                   "full_feature_agreement_matrix")


# ════════════════════════════════════════════════════════════════════════════
def main():
    print("Figure 1: statistical comparisons")
    fig1_stat_tests()
    print("Figure 2: accuracy-variability plane")
    fig2_accuracy_variability()
    print("Figures 3 and 4: feature agreement matrices")
    fig3_fig4_agreement()
    print("\nDone. Upload the four PDFs from the repo root to Overleaf.")


if __name__ == "__main__":
    main()
