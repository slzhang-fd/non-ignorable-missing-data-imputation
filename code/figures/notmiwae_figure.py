"""Comparison with not-MIWAE in the setting of Simulation Study IV (Supplement, Section C.7).

usage: python notmiwae_figure.py RESULT_DIR OUT_DIR [--coverage own|median] [--with-ignorable] [--with-miwae]
  RESULT_DIR  folder with errors_s4.json and summary_s4.csv, written by
              code/simu_revision/notmiwae_study4/summarize_s4.py
  OUT_DIR     where fig_s4_notmiwae.pdf and .png are written
  By default the three methods that model non-ignorable missingness are shown: the proposed non-ignorable
  model (Study IV-2) and not-MIWAE with the correctly specified and the misspecified missingness mechanism.
  --coverage  own (default): the interval of each replicate uses the standard error estimated in that replicate;
              median: 1.96 x the median standard error over the replicates
Panel (a) shows the estimation errors and panel (b) the coverage rates, by parameter."""
import csv
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

args = [a for a in sys.argv[1:] if not a.startswith("--")]
res_dir = args[0] if len(args) > 0 else "."
out_dir = args[1] if len(args) > 1 else res_dir
cover_key = "cover_own"
if "--coverage" in sys.argv:
    cover_key = "cover_" + sys.argv[sys.argv.index("--coverage") + 1]
with_miwae = "--with-miwae" in sys.argv
with_ignorable = "--with-ignorable" in sys.argv

# (name in the result files, label, colour, marker); colours as in Figures S14 and S15
METHODS = [
    ("proposed, non-ignorable (IV-2)", "Proposed, non-ignorable", "#DE8F05", "s"),
    ("not-MIWAE, true form (y1) | MI, Rubin", "not-MIWAE, correctly specified mechanism", "#029E73", "^"),
    ("not-MIWAE, wrong form (y2) | MI, Rubin", "not-MIWAE, misspecified mechanism", "#CC78BC", "D"),
]
if with_ignorable:
    METHODS.insert(0, ("proposed, ignorable (IV-1)", "Proposed, ignorable", "#0173B2", "o"))
if with_miwae:
    METHODS.append(("MIWAE (ignorable) | MI, Rubin", "MIWAE, no missingness model", "#8C8C8C", "v"))

os.makedirs(out_dir, exist_ok=True)
errors = json.load(open(os.path.join(res_dir, "errors_s4.json")))
cover = {}
with open(os.path.join(res_dir, "summary_s4.csv")) as f:
    for r in csv.DictReader(f):
        if r.get(cover_key):
            cover[(r["method"], int(r["item"]))] = float(r[cover_key])
missing = [m[0] for m in METHODS if m[0] not in errors]
if missing:
    sys.exit("methods not found in errors_s4.json: %s" % missing)

INK, GRID = "#333333", "#D9D9D9"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#BFBFBF", "axes.linewidth": 0.8,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "xtick.major.size": 0, "ytick.major.size": 0, "pdf.fonttype": 42,
})
items = list(range(1, 11))
m = len(METHODS)
step = (0.8 if m >= 4 else 0.72) / m   # the methods of one parameter share this part of its unit slot
offsets = [(k - (m - 1) / 2) * step for k in range(m)]

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True,
                               gridspec_kw={"height_ratios": [1.45, 1], "hspace": 0.1})

for ax in (ax1, ax2):
    for j in items:                 # light band behind every other parameter, to keep the groups apart
        if j % 2 == 0:
            ax.axvspan(j - 0.5, j + 0.5, color="#F5F5F5", lw=0, zorder=0)
    ax.axvline(5.5, color="#9A9A9A", lw=0.8, zorder=1)
    ax.grid(axis="y", color=GRID, lw=0.7, zorder=0)
    ax.set_axisbelow(True)

# (a) estimation errors
for k, (name, _, colour, _) in enumerate(METHODS):
    err = errors[name]["error"]
    data = [[row[j - 1] for row in err] for j in items]
    bp = ax1.boxplot(data, positions=[j + offsets[k] for j in items], widths=step * 0.82, patch_artist=True,
                     manage_ticks=False, zorder=3,
                     flierprops=dict(marker="o", markersize=2.2, markerfacecolor="none", markeredgecolor="#666666",
                                     markeredgewidth=0.5))
    for box in bp["boxes"]:
        box.set(facecolor=colour, edgecolor=INK, linewidth=0.6)
    for part in ("whiskers", "caps"):
        for line in bp[part]:
            line.set(color=INK, linewidth=0.7)
    for line in bp["medians"]:
        line.set(color="white", linewidth=1.3)
ax1.axhline(0, color=INK, lw=1.0, ls="--", zorder=2)
ax1.set_ylabel("Estimation error")
lo, hi = ax1.get_ylim()
ax1.set_ylim(lo, hi + 0.09 * (hi - lo))
for x, text in [(3, "Continuous variables"), (8, "Binary variables")]:
    ax1.text(x, 0.975, text, transform=ax1.get_xaxis_transform(), ha="center", va="top", fontsize=9, color="#555555")
ax1.text(0.0, 1.02, "(a)", transform=ax1.transAxes, fontsize=10, fontweight="bold", va="bottom")

# (b) coverage
for k, (name, _, colour, marker) in enumerate(METHODS):
    ax2.scatter([j + offsets[k] for j in items], [cover[(name, j)] for j in items], s=42, color=colour, marker=marker,
                edgecolor=INK, linewidth=0.6, zorder=3)
ax2.axhline(0.95, color=INK, lw=1.0, ls="--", zorder=2)
ax2.set_ylim(0, 1.05)
ax2.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 0.95])
ax2.set_yticklabels(["0", "0.2", "0.4", "0.6", "0.8", "0.95"])
ax2.set_ylabel("Coverage rate")
ax2.set_xlabel("Parameter index")
ax2.set_xticks(items)
ax2.set_xlim(0.5, 10.5)
ax2.text(0.0, 1.03, "(b)", transform=ax2.transAxes, fontsize=10, fontweight="bold", va="bottom")

handles = [Line2D([], [], marker=mk, markersize=7, markerfacecolor=c, markeredgecolor=INK, markeredgewidth=0.6,
                  ls="none") for _, _, c, mk in METHODS]
fig.legend(handles, [lab for _, lab, _, _ in METHODS], loc="upper center", ncol=2 if m == 4 else 3, frameon=False,
           fontsize=9.5, handletextpad=0.3, columnspacing=2.2, bbox_to_anchor=(0.53, 1.0))
fig.subplots_adjust(left=0.085, right=0.985, bottom=0.085, top=0.875 if m == 4 else 0.905)
fig.savefig(os.path.join(out_dir, "fig_s4_notmiwae.pdf"))
fig.savefig(os.path.join(out_dir, "fig_s4_notmiwae.png"), dpi=200)
plt.close(fig)
print("wrote fig_s4_notmiwae.pdf and .png to", out_dir, "| coverage:", cover_key)
for name, lab, _, _ in METHODS:
    print("  item 1 coverage, %s: %.2f" % (lab, cover[(name, 1)]))
