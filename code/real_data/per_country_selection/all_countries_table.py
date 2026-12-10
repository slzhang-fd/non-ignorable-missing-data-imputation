"""Per-country N/nu_full table across the 16-config grid (1,1) ... (9,1).

Rows: all 29 ESS countries (sorted by N).
Columns: sample size N + 16 configurations, K_1 = 1..9 with K_2 in {1,2}
         where K_2 = 2 is included only for K_1 in {2,...,8} (i.e. (1,2)
         and (9,2) are omitted). (10,*) is also omitted.
Entries: N / nu_full(K_1, K_2). Bold = N/nu_full >= 10, or (1,1) for the
8 smallest-N countries (CY..NO) where no cell clears 10:1.

Outputs:
    n_over_nu_full_29countries.tex
    n_over_nu_full_29countries.csv
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

# Item / covariate layout matches the ESS application
N_CONT, N_BIN, N_ORD = 10, 0, 10
J          = N_CONT + N_BIN + N_ORD          # 20 items
MJ         = 4
N_COVS1    = 10

# Canonical 29-country name list (from real_data/post_analysis3.py:347)
CNTRY_NAMES = [
    "AT", "BE", "BG", "CH", "CY", "CZ", "DE", "DK", "EE",
    "ES", "FI", "FR", "GB", "HR", "HU", "IE", "IS", "IT",
    "LT", "LV", "ME", "NL", "NO", "PL", "PT", "RS", "SE",
    "SI", "SK",
]


def nu_subst(K1: int) -> int:
    tril = J * K1 - K1 * (K1 - 1) // 2
    return N_CONT + (J - N_ORD) + tril + N_ORD * MJ + K1 * N_COVS1


def nu_md(K1: int, K2: int) -> int:
    tril = J * K2 - K2 * (K2 - 1) // 2
    return J + tril + K2 * K1 + K2 * N_COVS1


def nu_full(K1: int, K2: int) -> int:
    return nu_subst(K1) + nu_md(K1, K2)


# Build the 16-config grid in the requested order:
#   (1,1), (2,1), (2,2), (3,1), (3,2), ..., (8,1), (8,2), (9,1)
configs = [(1, 1)]
for K1 in range(2, 9):
    configs.append((K1, 1))
    configs.append((K1, 2))
configs.append((9, 1))
assert configs[0] == (1, 1) and configs[-1] == (9, 1)

labels      = [f"({K1},{K2})" for K1, K2 in configs]
nu_full_vec = [nu_full(K1, K2) for K1, K2 in configs]

# Sample sizes per country from response_xcov_data.csv
csv_path = "../response_xcov_data.csv"
df = pd.read_csv(csv_path)
counts = df["cntry"].value_counts().sort_index()
# `cntry` is integer index 0..28 matching CNTRY_NAMES alphabetical order
N_per_country = {CNTRY_NAMES[i]: int(counts[i]) for i in range(len(CNTRY_NAMES))}

# Build DataFrame: rows sorted by N ascending
rows = []
for c in CNTRY_NAMES:
    N = N_per_country[c]
    row = {"Country": c, "N": N}
    for lab, nf in zip(labels, nu_full_vec):
        row[lab] = N / nf
    rows.append(row)
tbl = pd.DataFrame(rows).sort_values("N", ascending=True).reset_index(drop=True)

# Print to console
print("=== Parameter counts (nu_full) for each config ===")
print(f"{'config':>6}  {'nu_full':>7}")
for lab, nf in zip(labels, nu_full_vec):
    print(f"{lab:>6}  {nf:>7}")
print()
print("=== N / nu_full table (rows sorted by N ascending) ===")
print(f"{'Country':<7} {'N':>5} " + " ".join(f"{lab:>6}" for lab in labels))
for _, r in tbl.iterrows():
    cells = [f"{r[lab]:6.2f}" for lab in labels]
    print(f"{r['Country']:<7} {int(r['N']):>5} " + " ".join(cells))

# Save CSV
tbl.to_csv("n_over_nu_full_29countries.csv", index=False)
print()
print(f"saved n_over_nu_full_29countries.csv")

# Generate LaTeX. Long table - use small font and rotate header.
ncfg = len(labels)
hdr = " & ".join(f"{lab}" for lab in labels)
# Reference row: nu_full for each config (same across countries)
nu_row_cells = [f"{nf}" for nf in nu_full_vec]
nu_row = (r"  $\nu_{\mathrm{full}}$ & --- & " + " & ".join(nu_row_cells) + r" \\")

body_rows = []
for _, r in tbl.iterrows():
    cells = []
    row_max = max(r[lab] for lab in labels)
    forced_smallest = row_max < 10.0   # no config clears 10:1 -> bold (1,1)
    for lab in labels:
        v = r[lab]
        s = f"{v:.1f}"
        if v >= 10.0:
            cells.append(f"\\textbf{{{s}}}")
        elif forced_smallest and lab == "(1,1)":
            cells.append(f"\\textbf{{{s}}}")
        else:
            cells.append(s)
    body_rows.append(f"  {r['Country']} & {int(r['N'])} & " + " & ".join(cells) + r" \\")
body = "\n".join(body_rows)

tex = (
    "\\begin{table}[H]\n  \\centering\n  \\linespread{1}\\selectfont\n"
    "  \\setlength{\\tabcolsep}{3pt}\n  \\small\n"
    "  \\caption{Sample-size to full-model parameter-count ratio "
    "$N/\\nu_{\\mathrm{full}}(K_1, K_2)$ for the 29 ESS countries in the "
    "panel, used as the per-country reference for model selection. The grid "
    "spans $K_1 \\in \\{1,\\ldots,9\\}$ and $K_2 \\in \\{1, 2\\}$ (the "
    "configurations $(1,2)$ and $(9,2)$ are omitted); $\\nu_{\\mathrm{full}}$ "
    "counts all free parameters of the model including the missing-data "
    "mechanism. The top row reports $\\nu_{\\mathrm{full}}$ per configuration; "
    "remaining rows are countries sorted by $N$ ascending. Bold entries mark "
    "the configurations admissible for a country: those clearing "
    "$N/\\nu_{\\mathrm{full}} \\ge 10$, or, for the eight smallest-$N$ "
    "countries (CY, IS, LV, PT, SK, ME, SI, NO) where no configuration clears "
    "this threshold, the smallest available model $(1,1)$ as the operational "
    "choice.}\n"
    "  \\label{table:n_over_nu_full_29}\n"
    f"  \\begin{{tabular}}{{@{{}}l r *{{{ncfg}}}{{r}}@{{}}}}\n  \\toprule\n"
    f"  Country & $N$ & {hdr} \\\\\n"
    "  \\midrule\n"
    f"{nu_row}\n  \\midrule\n"
    f"{body}\n  \\bottomrule\n  \\end{{tabular}}\n\\end{{table}}\n"
)
Path("n_over_nu_full_29countries.tex").write_text(tex)
print(f"saved n_over_nu_full_29countries.tex")
