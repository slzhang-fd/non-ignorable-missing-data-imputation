"""Figures of Simulation Studies I to IV (main paper Figure 3, Supplement Figures S2 to S13).

Reads the per-replicate summaries in output/simulation_summaries/ (written by the *_summary.py scripts, and
included with these materials) and writes the panels to output/figures/, under the file names used in the
manuscript. Runs in under a minute on a laptop.

    python code/figures/simulation_figures.py

Four kinds of panel are drawn from the estimates, standard errors and true values of the replicates:
  point     mean estimate against the true value
  boxplot   estimation errors, estimate minus true value
  sd        median estimated standard error against the empirical standard deviation of the estimates
  cover     coverage of the 95% interval, estimate +/- 1.96 x the standard error estimated in the same replicate
For Study IV the coverage uses the exact population means (available in closed form up to one-dimensional
quadrature); the other panels use the Monte Carlo true values computed by the summary scripts, as in the paper.
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SUMMARIES = ROOT / "output" / "simulation_summaries"
FIGURES = ROOT / "output" / "figures"

# study file, label, folder and file-name pattern of the point / boxplot / sd panels ({a} = 1 marginal means,
# 2 conditional means; None = panel not shown in the paper), file name of the coverage panel, boxplot tick rule
STUDIES = [
    ("studyI1", "Study I-1", "simu1_1_figures/analysis{a}_{kind}_redo3", ("point", "boxplot", "sd"), "simu1_1_analysis{a}_cover", "first"),
    ("studyI2", "Study I-2", "simu1_2_figures/analysis{a}_{kind}_redo2", ("point", "boxplot", "sd"), "simu1_2_analysis{a}_cover", "first"),
    ("studyII1", "Study II-1", "simu2_1_figures/analysis{a}_{kind}_redo2", ("point", "boxplot", "sd"), "simu2_1_analysis{a}_cover", "first"),
    ("studyII2", "Study II-2", "simu2_2_figures/analysis{a}_{kind}_redo2", ("point", "box", "sd"), "simu2_2_analysis{a}_cover", "first"),
    ("studyIII_nonign_1f", "Study III, non-ignorable fit, K1=1", "simu3_1_figures/analysis{a}_{kind}_redo2_1f", ("boxplot",), "simu3_1_analysis{a}_cover_1f", "all"),
    ("studyIII_nonign_4f", "Study III, non-ignorable fit, K1=4", "simu3_1_figures/analysis{a}_{kind}_redo2_4f", ("boxplot",), "simu3_1_analysis{a}_cover_4f", "all"),
    ("studyIII_ign_1f", "Study III, ignorable fit, K1=1", "simu3_2_figures/analysis{a}_{kind}_redo2_1f", ("boxplot",), "simu3_2_analysis{a}_cover_1f", "all"),
    ("studyIII_ign_4f", "Study III, ignorable fit, K1=4", "simu3_2_figures/analysis{a}_{kind}_redo2_4f", ("boxplot",), "simu3_2_analysis{a}_cover_4f", "all"),
    ("studyIV1", "Study IV-1", "simu5_MNAR/simu4_1_analysis_{kind}", ("point", "boxplot", "sd"), "simu4_1_analysis_coverage", "all"),
    ("studyIV2", "Study IV-2", "simu5_MNAR/simu4_2_analysis_{kind}", ("point", "boxplot", "sd"), "simu4_2_analysis_coverage", "all"),
]
ANALYSES = [(1, "marginal_means"), (2, "conditional_means")]


def point_panel(truth, estimated_mean, path):
    """Mean estimate against the true value, with the identity line."""
    sns.set_style("whitegrid")
    plt.scatter(truth, estimated_mean, color="#1f77b4")
    lo, hi = min(truth.min(), estimated_mean.min()), max(truth.max(), estimated_mean.max())
    plt.axline((lo, lo), (hi, hi), color="black", linestyle="--", alpha=0.5)
    plt.xlabel("True Value", fontsize=12)
    plt.ylabel("Estimated Value", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.xlim(lo * 0.9, hi * 1.1)
    plt.ylim(lo * 0.9, hi * 1.1)
    plt.tight_layout()
    plt.savefig(path, format="png", dpi=300, bbox_inches="tight")
    plt.close("all")


def boxplot_panel(errors, path, xaxis_ticks=True):
    """Boxplots of the estimation errors over the replicates, one box per parameter."""
    sns.set_style("whitegrid")
    plt.figure(figsize=(8, 4))
    sns.boxplot(data=errors, color="skyblue", width=0.5, fliersize=2, linewidth=1,
                medianprops={"color": "red", "linewidth": 1.5}, boxprops={"alpha": 0.8})
    p = errors.shape[1]
    if xaxis_ticks:
        plt.xticks(range(p), range(1, p + 1))
    else:
        plt.xticks([])
    plt.xlim(-1, p)
    plt.axhline(y=0, color="black", linestyle="--", alpha=0.5)
    plt.xlabel("Parameter Index", fontsize=12)
    plt.ylabel("Estimation Error", fontsize=12)
    plt.tight_layout()
    plt.savefig(path, format="png", dpi=300, bbox_inches="tight")
    plt.close("all")


def sd_panel(empirical_sd, estimated_sd, path):
    """Estimated standard error against the empirical standard deviation of the estimates."""
    plt.scatter(empirical_sd, estimated_sd, color="#1f77b4")
    lo, hi = min(empirical_sd.min(), estimated_sd.min()), max(empirical_sd.max(), estimated_sd.max())
    plt.axline((lo, lo), (hi, hi), color="black", linestyle="--", alpha=0.5)
    plt.xlabel("Empirical Standard Error", fontsize=12)
    plt.ylabel("Estimated Standard Error", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.xlim(lo * 0.9, hi * 1.1)
    plt.ylim(lo * 0.9, hi * 1.1)
    plt.tight_layout()
    plt.savefig(path, format="png", dpi=300, bbox_inches="tight")
    plt.close("all")


def coverage_panel(coverage, path):
    """Coverage rate by parameter, with the nominal level as a dashed line."""
    with plt.rc_context():
        sns.set_style("whitegrid", {"grid.linestyle": "--"})
        plt.rcParams.update({"font.size": 10, "grid.alpha": 0.7})
        p = len(coverage)
        fig = plt.figure(figsize=(8, 4))
        plt.scatter(range(1, p + 1), coverage, s=45, color="#1f77b4", zorder=3)
        plt.axhline(y=0.95, color="red", linestyle="--", linewidth=1.5, label="95% Coverage")
        plt.ylim(0.0, 1.0)
        plt.xlim(0, p + 1)
        plt.xticks(range(1, p + 1, 1 if p <= 20 else 2))
        plt.xlabel("Parameter Index")
        plt.ylabel("Coverage Rate")
        plt.legend(loc="lower left")
        plt.tight_layout()
        plt.savefig(path, dpi=300)
        plt.close(fig)


rows = []
for study, label, pattern, kinds, cover_name, ticks in STUDIES:
    summary = json.loads((SUMMARIES / (study + ".json")).read_text())
    for a, key in ANALYSES:
        if key not in summary:
            continue
        s = summary[key]
        est, se, truth = np.array(s["est"]), np.array(s["se"]), np.array(s["truth"])
        n = est.shape[0]
        (FIGURES / pattern).parent.mkdir(parents=True, exist_ok=True)
        (FIGURES / "simu_R2").mkdir(parents=True, exist_ok=True)

        def out(kind):
            return str(FIGURES / (pattern.format(a=a, kind=kind) + ".png"))

        for kind in kinds:
            if kind == "point":
                point_panel(truth, est.mean(0), out(kind))
            elif kind == "sd":
                median_se = np.sort(se, axis=0)[(n - 1) // 2]  # the lower of the two middle values
                sd_panel(est.std(0, ddof=1), median_se, out(kind))
            else:
                boxplot_panel(est - truth, out(kind), xaxis_ticks=(ticks == "all" or a == 1))

        truth_cover = np.array(s["truth_exact"]) if "truth_exact" in s else truth
        coverage = (np.abs(est - truth_cover) <= 1.96 * se).mean(0)
        coverage_panel(coverage, FIGURES / "simu_R2" / (cover_name.format(a=a) + ".png"))
        for j, c in enumerate(coverage):
            rows.append([label, key, s["replicates"], j + 1, "%.2f" % c])
        print("%-36s %-17s replicates=%d parameters=%2d  coverage: mean %.3f, min %.2f" % (
            label, key, s["replicates"], len(coverage), np.mean(coverage), np.min(coverage)))

tables = ROOT / "output" / "tables"
tables.mkdir(parents=True, exist_ok=True)
with open(tables / "simulation_coverage_by_parameter.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["study", "analysis", "replicates", "parameter", "coverage"])
    w.writerows(rows)
print("figures written to", FIGURES)
