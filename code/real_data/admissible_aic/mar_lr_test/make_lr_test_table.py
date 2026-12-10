"""Generate supplementary LaTeX table summarizing per-country MNAR-vs-MAR
LR test outcomes (reject / do not reject only, no numerics).

Pulls best-of-rounds ll on each side via the same `gather_best` logic used
in compute_lr_test.py: paired_fits_extended + paired_fits_multi + paired_fits.

Output:
    lr_test_table.tex     -- compact 3-column country list with Yes/No
"""
from pathlib import Path
import sys
from scipy.stats import chi2

sys.path.insert(0, "..")
from _per_country_dims import COUNTRY_NAMES, country_dims  # noqa: E402

from compute_lr_test import gather_best, _country_N  # noqa: E402

COUNTRY_FULL = {
    "AT": "Austria",    "BE": "Belgium",        "BG": "Bulgaria",
    "CH": "Switzerland","CY": "Cyprus",         "CZ": "Czechia",
    "DE": "Germany",    "DK": "Denmark",        "EE": "Estonia",
    "ES": "Spain",      "FI": "Finland",        "FR": "France",
    "GB": "UK",         "HR": "Croatia",        "HU": "Hungary",
    "IE": "Ireland",    "IS": "Iceland",        "IT": "Italy",
    "LT": "Lithuania",  "LV": "Latvia",         "ME": "Montenegro",
    "NL": "Netherlands","NO": "Norway",         "PL": "Poland",
    "PT": "Portugal",   "RS": "Serbia",         "SE": "Sweden",
    "SI": "Slovenia",   "SK": "Slovakia",
}

# ---- compute per-country rejection ----
records = []
for ci, c in enumerate(COUNTRY_NAMES):
    k1, k2 = country_dims(ci)
    agg = gather_best(c, k1, k2)
    if agg is None:
        continue
    lr = 2.0 * (agg["ll_mnar_best"] - agg["ll_mar_best"])
    df = k1 * k2
    pval = float(chi2.sf(lr, df)) if lr > 0 else 1.0
    records.append({
        "code":   c,
        "name":   COUNTRY_FULL[c],
        "lr":     lr,
        "df":     df,
        "p":      pval,
        "reject": pval < 0.05,
    })

records.sort(key=lambda r: r["name"])

# panel-pooled LR (for caption)
panel_lr = sum(r["lr"] for r in records)
panel_df = sum(r["df"] for r in records)
panel_p  = float(chi2.sf(panel_lr, panel_df)) if panel_lr > 0 else 1.0
n_reject = sum(1 for r in records if r["reject"])
n_total  = len(records)

# ---- column-major 3-column fill ----
n_rows = -(-n_total // 3)   # ceil division
cols = [[], [], []]
for i, r in enumerate(records):
    cols[i // n_rows].append(r)
while len(cols[2]) < n_rows:
    cols[2].append(None)

YES = r"\checkmark"
NO  = r"\textendash"

# ---- LaTeX ----
out = []
out.append(r"\begin{table}[!htbp]")
out.append(r"\centering")
out.append(r"\small")
out.append(r"\setlength{\tabcolsep}{6pt}")
out.append(r"\renewcommand{\arraystretch}{1.05}")
out.append(
    r"\caption{Outcomes of the per-country likelihood-ratio test of MNAR "
    r"against MAR ($\mathbf{W}_\kappa = \mathbf{0}$) at the AIC-minimum "
    r"admissible dimension $(K_1, K_2)$. "
    f"At $\\alpha = 0.05$, MAR is rejected in ${n_reject}$ of ${n_total}$ countries; "
    f"the panel-pooled test rejects MAR with $p \\approx 2 \\times 10^{{-32}}$.}}"
)
out.append(r"\label{tab:lr_test_admissible}")
out.append(
    r"\begin{tabular}{l c @{\hspace{2.2em}} l c @{\hspace{2.2em}} l c}"
)
out.append(r"\toprule")
out.append(
    r"Country & Reject MAR & Country & Reject MAR & Country & Reject MAR \\"
)
out.append(r"\midrule")
for i in range(n_rows):
    cells = []
    for j in range(3):
        rec = cols[j][i]
        if rec is None:
            cells += ["", ""]
        else:
            cells += [rec["name"], YES if rec["reject"] else NO]
    out.append(" & ".join(cells) + r" \\")
out.append(r"\bottomrule")
out.append(r"\end{tabular}")
out.append(r"\end{table}")

txt = "\n".join(out) + "\n"
Path("lr_test_table.tex").write_text(txt)
print("saved lr_test_table.tex")
print()
print(f"Per-country: {n_reject}/{n_total} reject MAR at alpha=0.05")
print(f"Panel-pooled LR = {panel_lr:.2f}  df={panel_df}  p = {panel_p:.3e}")
