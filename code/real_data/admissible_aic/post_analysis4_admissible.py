"""Six MNAR-MI vs complete-case correlation figures with family income.

Mirrors real_data/post_analysis4_more_corr copy.py, but:
  - Per-country (K_1, K_2) read from _per_country_dims.country_dims.
  - Pickles loaded from admissible_aic/res/{country}_K{n_eta}_{n_xi}_rep{r}.pkl
    and averaged across ALL available reps per country.
  - Figures written to admissible_aic/figures_admissible/.

Each figure is the forest plot of the weighted Pearson correlation between
family income (hinctnta) and one of six fairness variables, comparing
MNAR-MI and complete-case estimates across the 29 ESS countries.

Variables (G-series from ESS justice/fairness module):
    netifr   (G14a)   net income unfairness
    occinfr  (G17a)   occupational income unfairness
    topinfr  (G18)    top incomes unfairly high
    btminfr  (G19)    bottom incomes unfairly low
    wltdffr  (G20)    wealth-distribution fairness
    ifrjob   (G5)     job-chance unfairness

Run from real_data/admissible_aic/:
    python3.11 post_analysis4_admissible.py
"""
import os
import pickle
import re
import sys
from pathlib import Path

import pandas
import torch

sys.path.append("..")
sys.path.append("../..")

from depend_funcs_ig_poly import (  # noqa: E402
    corr_analysis_model,
    calculate_corr_var_complete_data,
)
from plot_funcs import plot_estimates_with_confidence_intervals7  # noqa: E402
from _per_country_dims import COUNTRY_NAMES, country_dims  # noqa: E402

torch.set_default_tensor_type(torch.DoubleTensor)

# --- How the variance is combined across the fits of a country ---
# SE_AGG=median (default): median variance across the fits, which is the median of
#                          the standard errors (identical for an odd number of fits).
# SE_AGG=R1:               minimum variance across the fits (an earlier rule, kept for comparison).
SE_AGG = os.environ.get("SE_AGG", "median")


def aggregate_variance(v_stack):
    if SE_AGG == "R1":
        return v_stack.min(dim=0).values
    if SE_AGG != "median":
        raise ValueError("SE_AGG must be 'median' or 'R1'")
    if v_stack.shape[0] % 2 != 1:
        raise ValueError("median SE: an odd number of fits per country is required")
    return v_stack.median(dim=0).values

FIG_DIR     = "figures_admissible"
RES_DIR     = Path("res")
DATA_CSV    = Path("../response_xcov_data.csv")
WEIGHTS_CSV = Path("../post_weights.csv")

# pairs to correlate with the first column (hinctnta)
SELECTED_COLS = [
    "hinctnta",   # family income
    "netifr",     # G14a
    "occinfr",    # G17a
    "topinfr",    # G18
    "btminfr",    # G19
    "wltdffr",    # G20
    "ifrjob",     # G5 (previous)
]
N_VARS = len(SELECTED_COLS) - 1   # 6 fairness variables


def select_data(responses, cols_names, kk):
    """Pick (hinctnta, fairness_var_kk) for the kk-th fairness variable."""
    idx = [cols_names.index(col) for col in SELECTED_COLS if col in cols_names]
    return responses[:, [idx[0], idx[kk + 1]]]


def find_reps_for(country: str, n_eta: int, n_xi: int):
    pat = re.compile(rf"^{re.escape(country)}_K{n_eta}_{n_xi}_rep(\d+)\.pkl$")
    return sorted(int(m.group(1)) for f in os.listdir(RES_DIR)
                  if (m := pat.match(f)))


# ---- load original data + weights ----
with open(WEIGHTS_CSV) as f:
    weights = pandas.read_csv(f, header=0)
    weights = torch.tensor(weights.values, dtype=torch.double)

with open(DATA_CSV) as f:
    responses_df = pandas.read_csv(f, header=0)
cols_names = list(responses_df.columns[1:21])

TP1_ori = []
for ci in range(29):
    sub = responses_df[responses_df["cntry"] == ci].iloc[:, 1:]
    TP1_ori.append(torch.tensor(sub.values[:, :20], dtype=torch.double))

# ---- complete-case baselines ----
indices = [cols_names.index(col) for col in SELECTED_COLS if col in cols_names]
ori_res = torch.zeros(29, N_VARS)
ori_std = torch.zeros(29, N_VARS)
for ci in range(29):
    w = weights[weights[:, 0] == ci, 1]
    for kk in range(N_VARS):
        ori_res[ci, kk], ori_std[ci, kk] = calculate_corr_var_complete_data(
            TP1_ori[ci][:, [indices[0], indices[kk + 1]]], w
        )

# ---- MNAR-MI estimates: average over available reps per country ----
print("=== Reps used per country ===")
rho_by_country  = {c: [] for c in COUNTRY_NAMES}   # list of (N_VARS,) tensors per rep
rvar_by_country = {c: [] for c in COUNTRY_NAMES}

for ci, c in enumerate(COUNTRY_NAMES):
    k1, k2 = country_dims(ci)
    reps_avail = find_reps_for(c, k1, k2)
    if not reps_avail:
        print(f"  WARNING: no reps for {c} at K=({k1},{k2})")
        continue
    print(f"  {c:<2}  K=({k1},{k2})  reps={reps_avail}")
    w = weights[weights[:, 0] == ci, 1]
    for r in reps_avail:
        with open(RES_DIR / f"{c}_K{k1}_{k2}_rep{r}.pkl", "rb") as f:
            (responses_all, S_ij_all1, S_i_obs, D_hat_i_all, Lambda_hat,
             _, _, _, _, _, _) = pickle.load(f)
        rho_rep  = torch.zeros(N_VARS)
        rvar_rep = torch.zeros(N_VARS)
        for kk in range(N_VARS):
            corr_y = [select_data(r_, cols_names, kk) for r_ in responses_all]
            rho_hat, rho_var = corr_analysis_model(
                corr_y, S_ij_all1, S_i_obs, D_hat_i_all, Lambda_hat, w
            )
            rho_rep[kk]  = rho_hat.detach().reshape(-1)[0]
            rvar_rep[kk] = rho_var.detach().reshape(-1)[0]
        rho_by_country[c].append(rho_rep)
        rvar_by_country[c].append(rvar_rep)

# Aggregate: mean for point estimate, MIN across reps for variance (matches
# post_analysis4_more_corr copy.py: .min(dim=2)[0]).
rho_hat_all  = torch.zeros(29, N_VARS)
rho_vars_all = torch.zeros(29, N_VARS)
for ci, c in enumerate(COUNTRY_NAMES):
    if not rho_by_country[c]:
        continue
    r_stack  = torch.stack(rho_by_country[c],  dim=0)   # (n_reps, N_VARS)
    rv_stack = torch.stack(rvar_by_country[c], dim=0)
    rho_hat_all[ci]  = r_stack.mean(dim=0)
    rho_vars_all[ci] = aggregate_variance(rv_stack)

# ---- Plots ----
os.makedirs(FIG_DIR, exist_ok=True)
for kk in range(N_VARS):
    fairness_var = SELECTED_COLS[kk + 1]
    plot_estimates_with_confidence_intervals7(
        rho_hat_all[:, kk].squeeze(),
        rho_vars_all[:, kk].squeeze(),
        ori_res[:, kk],
        ori_std[:, kk],
        "correlation_family_income_and_" + fairness_var,
        output_dir=FIG_DIR,
        ylabel="Correlation with family income",
    )
# ---- numbers behind each figure (one CSV per figure) and the per-fit values ----
CSV_DIR = "csv_admissible"
os.makedirs(CSV_DIR, exist_ok=True)
for kk in range(N_VARS):
    pandas.DataFrame({
        "country": COUNTRY_NAMES,
        "cc_estimate": ori_res[:, kk].numpy(),
        "cc_se": ori_std[:, kk].clamp(min=0).sqrt().numpy(),   # ori_std holds the variance
        "mi_estimate": rho_hat_all[:, kk].numpy(),
        "mi_se": rho_vars_all[:, kk].clamp(min=0).sqrt().numpy(),
        "n_fits": [len(rho_by_country[c]) for c in COUNTRY_NAMES],
    }).to_csv(os.path.join(
        CSV_DIR, f"correlation_family_income_and_{SELECTED_COLS[kk + 1]}.csv"), index=False)
_rows = []
for ci, c in enumerate(COUNTRY_NAMES):
    for r, b, v in zip(find_reps_for(c, *country_dims(ci)),
                       rho_by_country[c], rvar_by_country[c]):
        for kk in range(N_VARS):
            _rows.append({"country": c, "fit": r, "quantity": SELECTED_COLS[kk + 1],
                          "mi_estimate": float(b[kk]), "mi_variance": float(v[kk])})
pandas.DataFrame(_rows).to_csv(os.path.join(CSV_DIR, "per_fit_correlations.csv"), index=False)

print(f"\nFigures saved to: {FIG_DIR}/correlation_family_income_and_*.png")
