# Figures 5, 6, S20 and S21 with calibrated cutpoints, from the files written by make_tables.py.
# Runs on a laptop in a few seconds.
#     python make_figures.py
# Writes the PNG files to output/ess/calibrated_cutpoints/figures/ and copies them to output/figures/real_res_R2/
# under the file names of the manuscript. The layout follows code/plot_funcs.py and the figure functions of
# admissible_aic/self_interest_admissible.py and regen_selection_contrast_heatmap.py.
from pathlib import Path
import shutil
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "DejaVu Sans"
ROOT = Path(__file__).resolve().parents[3]
FIG = ROOT / "output/ess/calibrated_cutpoints/figures"
PAPER = ROOT / "output/figures/real_res_R2"; PAPER.mkdir(parents=True, exist_ok=True)
GAP = "self_interest_gap_forest_cc_vs_mnar_low02_high_07"


def forest(e1, s1, e2, s2, labels, ylabel, path, desc=True):
    ci1, ci2 = 1.96 * s1, 1.96 * s2; order = np.argsort(-e1) if desc else np.argsort(e1, kind="stable")
    e1, e2, ci1, ci2 = e1[order], e2[order], ci1[order], ci2[order]; names = [labels[i] for i in order]
    idx = np.arange(len(names)); off = 0.18 if desc else -0.18; cc = "#888888"
    lo = min((e1 - ci1).min(), (e2 - ci2).min()); hi = max((e1 + ci1).max(), (e2 + ci2).max())
    fig, ax = plt.subplots(figsize=(7.5, 2.6))
    if (not desc) or lo < 0 < hi: ax.axhline(0, color="grey", linewidth=0.8, linestyle="--")
    else: ax.yaxis.grid(True, color="#DDDDDD", linewidth=0.4, zorder=0); ax.set_axisbelow(True)
    ax.errorbar(idx + off, e2, yerr=ci2, fmt="s", color=cc, ecolor=cc, markersize=2.6, elinewidth=0.6, capsize=1.6, label="Complete case")
    ax.errorbar(idx - off, e1, yerr=ci1, fmt="o", color="black", ecolor="black", markersize=2.6, elinewidth=0.6, capsize=1.6, label="MNAR-MI")
    ax.set_xticks(idx); ax.set_xticklabels(names, rotation=60, ha="right", fontsize=6.5); ax.set_ylabel(ylabel, fontsize=8.5, labelpad=4)
    ax.tick_params(axis="both", labelsize=7.5, length=0)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.legend(fontsize=7.5, loc="upper right" if desc else "upper left", frameon=False, handletextpad=0.4, borderaxespad=0.4)
    fig.savefig(path, format="png", dpi=300, bbox_inches="tight"); plt.close(fig)


# Figures 5 and S20: proportions by country
for name, yl in (("top_income", "Top incomes unfairly high"), ("bottom_income", "Bottom incomes unfairly low")):
    p = pd.read_csv(FIG / f"{name}.csv")
    forest(p.mi_estimate.to_numpy(), p.mi_se.to_numpy(), p.cc_estimate.to_numpy(), p.cc_se.to_numpy(), list(p.country), yl, FIG / f"{name}.png")
# Figure 6: income-group gap
p = pd.read_csv(FIG / f"{GAP}.csv")
forest(100 * p.mi_estimate.to_numpy(), 100 * p.mi_se.to_numpy(), 100 * p.cc_estimate.to_numpy(), 100 * p.cc_se.to_numpy(),
       [f"{c}  ({100 * m:.1f}%)" for c, m in zip(p.country, p.cc_exclusion_rate)], "Self-interest gap (percentage points)",
       FIG / f"{GAP}.png", desc=False)
# Figure S21: estimated difference between item nonrespondents and respondents
M = pd.read_csv(FIG / "selection_contrast_heatmap_values.csv", index_col=0); mat = M.to_numpy(); vmax = float(np.abs(mat).max())
fig, ax = plt.subplots(figsize=(5.0, 8.0)); im = ax.imshow(mat, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
ax.set_xticks(range(4)); ax.set_xticklabels(M.columns, rotation=35, ha="right", fontsize=8)
ax.set_yticks(range(len(M))); ax.set_yticklabels(M.index, fontsize=8); ax.tick_params(axis="both", length=0)
for sp in ax.spines.values(): sp.set_visible(False)
ax.set_title("Model-implied difference between item nonrespondents and respondents", fontsize=9, pad=8)
for i in range(mat.shape[0]):
    for j in range(4):
        ax.text(j, i, f"{mat[i, j]:.1f}", ha="center", va="center", fontsize=6.5, color="white" if abs(mat[i, j]) > 0.6 * vmax else "black")
cb = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.02)
cb.set_label("Difference in % responding 'yes'\n(nonrespondents \u2212 respondents)", fontsize=7); cb.ax.tick_params(labelsize=7)
fig.savefig(FIG / "selection_contrast_heatmap_nomiss.png", dpi=300, bbox_inches="tight"); plt.close(fig)

# The manuscript places a title over Figure 6 at a fixed position, so the three forest plots are trimmed to the
# frame of the files used there (1918 x 732, 1918 x 737 and 1934 x 856 pixels).
try:
    from PIL import Image
    for n, size, box in (("top_income", (1920, 732), (1, 0, 1919, 732)), ("bottom_income", (1920, 737), (1, 0, 1919, 737)),
                         (GAP, (1936, 882), (1, 26, 1935, 882))):
        im = Image.open(FIG / f"{n}.png")
        if im.size == size: im.crop(box).save(FIG / f"{n}.png", dpi=(300, 300))
except ImportError:
    pass
for n in ("top_income", "bottom_income", GAP, "selection_contrast_heatmap_nomiss"):
    shutil.copy(FIG / f"{n}.png", PAPER / f"{n}.png")
print("figures written to", FIG, "and", PAPER)
