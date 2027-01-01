"""Sensitivity of the ESS results to the number of substantive factors (Supplement, Section D.5).

Input : output/ess/calibrated_cutpoints/r24_summary_by_country.csv, written by
        code/real_data/calibrated_cutpoints/make_tables.py (five fits per country and model;
        estimate = mean over the fits, standard error = median over the fits; calibrated cutpoints)
Output: output/figures/real_res_R2/r24_fig_sens.pdf and .png
        (a) estimates under the larger models against the selected model
        (b) ratio of the standard errors to those of the selected model
"""
from pathlib import Path
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output" / "figures" / "real_res_R2"
OUT.mkdir(parents=True, exist_ok=True)
s = pd.read_csv(ROOT / "output" / "ess" / "calibrated_cutpoints" / "r24_summary_by_country.csv")
INK, BLUE, ORANGE = "#191919", "#257de0", "#f47230"
ST = {1: dict(color=BLUE, marker="^", label="$K_1+1$"), 2: dict(color=ORANGE, marker="s", label="$K_1+2$")}
NAMES = {"equality_G26": ("Equality norm (%)", 100), "equity_G27": ("Equity norm (%)", 100),
         "top_income_unfair_G18": ("Top incomes too high (%)", 100),
         "bottom_income_unfair_G19": ("Bottom incomes too low (%)", 100),
         "self_interest_gap": ("Self-interest gap (points)", 100),
         "corr_income_topinfr": ("Income correlation", 1)}
SHORT = ["Equality", "Equity", "Top\nincomes", "Bottom\nincomes", "Self-interest\ngap", "Correlation"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "pdf.fonttype": 42})

def agreement(axes):
    for ax, (e, (title, sc)) in zip(axes, NAMES.items()):
        d = s[s.estimand == e]
        b = d[d.offset == 0].set_index("country")
        x = sc * b.mean_estimate; half = sc * 1.96 * b.se_median
        lo, hi = (x - half).min(), (x + half).max(); pad = 0.04 * (hi - lo); lo -= pad; hi += pad
        ax.plot([lo, hi], [lo, hi], color="#8c8c8c", lw=0.7, zorder=1)
        ax.vlines(x, x - half, x + half, color="#c9c9c9", lw=1.6, zorder=2)
        for o in (2, 1):
            y = sc * d[d.offset == o].set_index("country").loc[b.index, "mean_estimate"]
            ax.plot(x, y, ls="none", marker=ST[o]["marker"], ms=(3.0 if o == 1 else 4.0), color=ST[o]["color"], mec="white", mew=0.3, zorder=6 - o)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal", adjustable="box")
        ax.set_title(title, fontsize=8, loc="left"); ax.tick_params(length=2, width=0.5)
        ax.locator_params(nbins=5)
    handles = [Line2D([], [], ls="none", marker=ST[o]["marker"], ms=4.5, color=ST[o]["color"], label=ST[o]["label"]) for o in (1, 2)]
    handles += [Line2D([], [], color="#c9c9c9", lw=1.8, label="95% interval, selected model"), Line2D([], [], color="#8c8c8c", lw=0.8, label="No change")]
    return handles

def se_panel(ax):
    rng = np.random.default_rng(1)
    for k, e in enumerate(NAMES):
        for o, dx in ((1, -0.19), (2, 0.19)):
            r = s[(s.estimand == e) & (s.offset == o)].se_ratio_median_vs_base.values
            ax.plot(k + dx + rng.uniform(-0.09, 0.09, len(r)), r, ls="none", marker=ST[o]["marker"], ms=2.8,
                    color=ST[o]["color"], alpha=0.55, mec="none")
            m = np.median(r)
            ax.hlines(m, k + dx - 0.15, k + dx + 0.15, color=INK, lw=1.4, zorder=5)
            ax.text(k + dx, 3.45, f"{m:.2f}", ha="center", va="bottom", fontsize=7, color=INK)
    ax.axhline(1, color="#8c8c8c", lw=0.7, zorder=0)
    ax.set_yscale("log"); ax.set_ylim(0.42, 4.1); ax.set_yticks([0.5, 0.75, 1, 1.5, 2, 3]); ax.set_yticklabels(["0.5", "0.75", "1", "1.5", "2", "3"])
    ax.minorticks_off(); ax.set_xticks(range(6)); ax.set_xticklabels(SHORT); ax.set_xlim(-0.6, 5.6)
    ax.set_ylabel("SE / SE of selected model"); ax.tick_params(length=2, width=0.5)

# ---- estimates and standard errors ----
fig = plt.figure(figsize=(7.0, 8.0), layout="constrained")
top, bot = fig.subfigures(2, 1, height_ratios=[2.25, 1], hspace=0.04)
axes = list(top.subplots(2, 3).ravel())
h = agreement(axes)
for ax in axes[3:]: ax.set_xlabel("Estimate, selected model")
for ax in (axes[0], axes[3]): ax.set_ylabel("Estimate, larger model")
top.suptitle("(a) Estimates under the larger models against the selected model", x=0.01, ha="left", fontsize=9, fontweight="bold")
top.legend(handles=h, ncol=4, frameon=False, loc="outside lower center", fontsize=7.5, handletextpad=0.4, columnspacing=1.4)
axb = bot.subplots(); se_panel(axb)
bot.suptitle("(b) Standard errors relative to the selected model (29 countries; bar and number: median)", x=0.01, ha="left", fontsize=9, fontweight="bold")
fig.savefig(OUT / "r24_fig_sens.pdf", bbox_inches="tight")
fig.savefig(OUT / "r24_fig_sens.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print("wrote r24_fig_sens.pdf and .png to", OUT)
