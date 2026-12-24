"""
figures_tables.py
Prints the LaTeX bodies of the result tables from saved results.
Captions and notes belong to the manuscript and are not written here.
The manuscript figures are written by make_figures.py only.
ZERO hardcoded result values. Every number is loaded from a CSV.

Input CSVs (all under results/):
  experiment1/experiment_summary.csv      → Table 3
  stability/aggregated_summary.csv        → Table 4
  stability/bootstrap_ci_delta_r2.csv     → Table 5
  efficiency/timing_summary.csv           → Tables 4 and 6

Output files (all under results/figures_tables/):
  table3_overall_results.tex
  table4_stability.tex
  table5_generalization_gap.tex
  table6_timing.tex

Bold marks the best and underline the second-best value.

Run from the repository root:
  python src/experiments/figures_tables.py
"""

from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd

# ── paths ────────────────────────────────────────────────────────────────────
R         = Path("results")
EXP1      = R / "experiment1"
STAB      = R / "stability"
EFF       = R / "efficiency"
OUT       = R / "figures_tables"

METHODS      = ["DC", "MI", "MIC", "XI"]
METHOD_LABEL = {"DC": "DC", "MI": "MI", "MIC": "MIC", "XI": r"$\xi_n$"}
MODELS       = [("lightgbm", "LightGBM"), ("rf", "Random forest"),
                ("lasso", "Lasso"), ("elastic_net", "Elastic net")]


# ── helpers ──────────────────────────────────────────────────────────────────
def load_csv(path):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Required CSV not found: {p}")
    return pd.read_csv(p)


def fixed(value, nd):
    """Round half up on the decimal value as stored, so 9.895 prints as 9.90."""
    return str(Decimal(str(value)).quantize(Decimal(1).scaleb(-nd), ROUND_HALF_UP))


def pm(means, stds, nd):
    return [rf"{fixed(m, nd)} \pm {fixed(s, nd)}" for m, s in zip(means, stds)]


def mark(cells, values, higher):
    """Bold the best and underline the second-best cell. Equal values share a rank."""
    ranked = sorted(set(values), reverse=higher)
    out = []
    for cell, v in zip(cells, values):
        if v == ranked[0]:
            cell = r"\mathbf{" + cell + "}"
        elif v == ranked[1]:
            cell = r"\underline{" + cell + "}"
        out.append(f"${cell}$")
    return out


def write_tabular(name, spec, header, blocks):
    """Write one tabular. blocks is a list of row lists, separated by rules."""
    lines = [r"\begin{tabular}{" + spec + "}", r"\toprule", header + r" \\"]
    for rows in blocks:
        lines.append(r"\midrule")
        lines += [" & ".join(row) + r" \\" for row in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    path = OUT / name
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  wrote {path}")


# ── Table 3: Experiment 1, test performance at 20% retention ─────────────────
def table3_overall_results():
    df = load_csv(EXP1 / "experiment_summary.csv")
    df = df[df["threshold_pct"] == 20].set_index(["model", "method"])

    blocks = []
    for model, label in MODELS:
        d = df.loc[model].loc[METHODS]
        columns = []
        for col, nd, higher in [("test_r2", 3, True), ("test_rmse", 2, False),
                                ("test_mae", 2, False)]:
            cells = [fixed(v, nd) for v in d[col]]
            # ranked at the printed precision, so ties are marked jointly
            columns.append(mark(cells, [Decimal(c) for c in cells], higher))
        columns.append([fixed(v, 2) for v in d["cv_rmse"]])     # not ranked
        blocks.append([[label if k == 0 else "", METHOD_LABEL[m]]
                       + [c[k] for c in columns] for k, m in enumerate(METHODS)])

    write_tabular(
        "table3_overall_results.tex", "@{}llcccc@{}",
        r"Model & Method & $R^2\,\uparrow$ & RMSE (K)\,$\downarrow$ "
        r"& MAE (K)\,$\downarrow$ & CV RMSE (K)\,$\downarrow$", blocks)


# ── Table 4: Experiment 2, accuracy, variability, stability, scoring time ────
def table4_stability():
    df = load_csv(STAB / "aggregated_summary.csv").set_index("method").loc[METHODS]
    t  = load_csv(EFF / "timing_summary.csv").set_index("method").loc[METHODS]["mean_time_s"]

    columns = [
        mark(pm(df["r2_mean"], df["r2_std"], 3), df["r2_mean"], True),
        mark(pm(df["rmse_mean"], df["rmse_std"], 2), df["rmse_mean"], False),
        mark(pm(df["mae_mean"], df["mae_std"], 2), df["mae_mean"], False),
        mark([fixed(v, 2) + r"\%" for v in df["cov_r2_pct"]], df["cov_r2_pct"], False),
        mark(pm(df["jaccard_mean"], df["jaccard_std"], 3), df["jaccard_mean"], True),
        # MIC takes minutes, so its scoring time is printed to one decimal
        mark([fixed(v, 1 if v >= 100 else 2) for v in t], t, False),
    ]
    rows = [[METHOD_LABEL[m]] + [c[k] for c in columns] for k, m in enumerate(METHODS)]
    write_tabular(
        "table4_stability.tex", "lcccccc",
        r"Method & $R^2$ & RMSE (K) & MAE (K) & CoV($R^2$) & Jaccard & Scoring (s)",
        [rows])


# ── Table 5: Experiment 2, generalization gap with BCa intervals ─────────────
def table5_generalization_gap():
    df  = load_csv(STAB / "bootstrap_ci_delta_r2.csv").sort_values("delta_r2_mean")
    gap = mark(pm(df["delta_r2_mean"], df["delta_r2_std"], 3), df["delta_r2_mean"], False)
    ci  = [f"[{fixed(lo, 3)}, {fixed(hi, 3)}]"
           for lo, hi in zip(df["delta_r2_bca_lo"], df["delta_r2_bca_hi"])]
    rows = [[METHOD_LABEL[m], g, c] for m, g, c in zip(df["method"], gap, ci)]
    write_tabular(
        "table5_generalization_gap.tex", "lcc",
        r"Method & $\Delta R^2$ (mean $\pm$ std) & BCa 95\% CI", [rows])


# ── Table 6: cost of the feature-scoring step ────────────────────────────────
def table6_timing():
    df    = load_csv(EFF / "timing_summary.csv").sort_values("mean_time_s")
    mean  = df["mean_time_s"]
    ratio = df["xi_speedup_vs_method"]      # method time divided by xi_n time

    def times(v):
        if v >= 1000:
            return f"{int(fixed(v, 0)):,}".replace(",", "{,}") + r"\times"
        return fixed(v, 1 if v >= 10 else 2) + r"\times"

    columns = [
        mark([fixed(v, 3) for v in mean], mean, False),
        [fixed(v, 3) for v in df["std_time_s"]],                # not ranked
        mark([fixed(v, 1) for v in df["time_per_feature_ms"]],
             df["time_per_feature_ms"], False),
        mark([times(v) for v in ratio], ratio, False),
    ]
    rows = [[METHOD_LABEL[m]] + [c[k] for c in columns] for k, m in enumerate(df["method"])]
    write_tabular(
        "table6_timing.tex", "lcccc",
        r"Method & Mean Time (s) & Std (s) & Time per Feature (ms) & Relative to $\xi_n$",
        [rows])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("Generating tables...")
    table3_overall_results()
    table4_stability()
    table5_generalization_gap()
    table6_timing()
    print(f"\nTable bodies written to {OUT}/")


if __name__ == "__main__":
    main()
