"""Post-analysis figures using per-country AIC-min-among-admissible dims.

Mirrors real_data/post_analysis3 copy.py, but:
  - Per-country (K_1, K_2) is read from _per_country_dims.country_dims rather
    than fixed at (4,1).
  - Pickles loaded from admissible_aic/res/{country}_K{n_eta}_{n_xi}_rep{r}.pkl.
  - Averages across ALL reps available per country (auto-discovered;
    typically 5; falls back to whatever is on disk per country).
  - Figures written to admissible_aic/figures_admissible/ (passed via the
    plot function's `output_dir` argument).

Run from real_data/admissible_aic/:
    python3.11 post_analysis_admissible.py
"""
import os
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas
import pandas as pd
import torch
from scipy import stats

sys.path.append("..")
sys.path.append("../..")

from depend_funcs_ig_poly import (  # noqa: E402
    mean_analysis_model,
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

FIG_DIR = "figures_admissible"
RES_DIR = Path("res")
DATA_CSV  = Path("../response_xcov_data.csv")
WEIGHTS_CSV = Path("../post_weights.csv")


# --- transforms (verbatim from post_analysis3 copy.py) ---
def my_trans(responses, cols_names):
    responses_trans = responses.clone()
    selected_cols = ["sofrdst", "sofrwrk", "sofrpr", "sofrprv",
                     "topinfr", "btminfr", "frprtpl"]
    indices = [cols_names.index(col) for col in selected_cols if col in cols_names]
    responses_trans[:, indices[0]] = (responses_trans[:, indices[0]] < 1.5).double()
    responses_trans[:, indices[1]] = (responses_trans[:, indices[1]] < 1.5).double()
    responses_trans[:, indices[2]] = (responses_trans[:, indices[2]] < 1.5).double()
    responses_trans[:, indices[3]] = (responses_trans[:, indices[3]] < 1.5).double()
    responses_trans[:, indices[4]] = (responses_trans[:, indices[4]] > 0.45).double()
    responses_trans[:, indices[5]] = (responses_trans[:, indices[5]] < 0.35).double()
    responses_trans[:, indices[6]] += 1.0
    return responses_trans[:, indices]


def select_data(responses, cols_names):
    responses_selected = responses.clone()
    selected_cols = ["ifredu", "hinctnta", "ifrjob"]
    indices = [cols_names.index(col) for col in selected_cols if col in cols_names]
    return responses_selected[:, indices]


def calcu_res_std_lt(ori_variable, threshold, weights_reps):
    observed_loc = ~ori_variable.isnan()
    num = ((ori_variable < threshold).double() * weights_reps).sum()
    denom = weights_reps[observed_loc].sum()
    res = num / denom
    std = (
        res * (1.0 - res)
        * weights_reps[observed_loc].square().sum()
        / weights_reps[observed_loc].sum().square()
    ).sqrt()
    return res, std


def calcu_res_std_gt(ori_variable, threshold, weights_reps):
    observed_loc = ~ori_variable.isnan()
    num = ((ori_variable > threshold).double() * weights_reps).sum()
    denom = weights_reps[observed_loc].sum()
    res = num / denom
    std = (
        res * (1.0 - res)
        * weights_reps[observed_loc].square().sum()
        / weights_reps[observed_loc].sum().square()
    ).sqrt()
    return res, std


def find_reps_for(country: str, n_eta: int, n_xi: int):
    """Return sorted list of available rep indices for this country."""
    pattern = re.compile(
        rf"^{re.escape(country)}_K{n_eta}_{n_xi}_rep(\d+)\.pkl$"
    )
    reps = []
    for f in os.listdir(RES_DIR):
        m = pattern.match(f)
        if m:
            reps.append(int(m.group(1)))
    return sorted(reps)


# ---- load original data + weights ----
with open(WEIGHTS_CSV) as f:
    weights = pandas.read_csv(f, header=0)
    weights = torch.tensor(weights.values, dtype=torch.double)

with open(DATA_CSV) as f:
    responses = pandas.read_csv(f, header=0)
cols_names = list(responses.columns[1:20])

TP1_ori = []
x_covs1_ori = []
missing_rates = []
for reps in range(29):
    sub = responses[responses["cntry"] == reps].iloc[:, 1:]
    ts  = torch.tensor(sub.values[:, :20], dtype=torch.double)
    x1  = torch.tensor(sub.values[:, 20:-1], dtype=torch.double)
    TP1_ori.append(ts)
    x_covs1_ori.append(x1)
    missing_rates.append(
        (ts[:, [cols_names.index("ifrjob"), cols_names.index("hinctnta")]]
         .isnan().sum(1) > 0).float().mean().item()
    )

# ---- load imputed data per country, averaging over all available reps ----
# Per-country selected dims
selected_dims = {COUNTRY_NAMES[i]: country_dims(i) for i in range(29)}
print("=== Available reps per country ===")
for ci, c in enumerate(COUNTRY_NAMES):
    k1, k2 = selected_dims[c]
    rps = find_reps_for(c, k1, k2)
    print(f"  {c:<2}  K=({k1},{k2})  reps={rps}")
print()

beta_hat_all_reps = []   # list per rep-axis (variable-length); index by country
beta_vars1_all_reps = []
rho_hat_all_reps = []
rho_vars1_all_reps = []

# For simpler downstream averaging: per-country, store list of (beta_hat, beta_vars)
beta_hat_by_country = {c: [] for c in COUNTRY_NAMES}
beta_vars_by_country = {c: [] for c in COUNTRY_NAMES}
rho_hat_by_country  = {c: [] for c in COUNTRY_NAMES}
rho_vars_by_country = {c: [] for c in COUNTRY_NAMES}

for ci, c in enumerate(COUNTRY_NAMES):
    k1, k2 = selected_dims[c]
    reps_avail = find_reps_for(c, k1, k2)
    if not reps_avail:
        print(f"WARNING: no reps for {c} at K=({k1},{k2})")
        continue
    weights_reps = weights[weights[:, 0] == ci, 1]
    for r in reps_avail:
        path = RES_DIR / f"{c}_K{k1}_{k2}_rep{r}.pkl"
        with open(path, "rb") as f:
            (
                responses_all, S_ij_all1, S_i_obs, D_hat_i_all,
                Lambda_hat, params_vars, params_vars1,
                beta_hat, beta_vars1, params_hat, responses_masked,
            ) = pickle.load(f)
        # part1: 7 binarised/transformed variables
        trans_y = [my_trans(r_, cols_names) for r_ in responses_all]
        b_hat, b_vars = mean_analysis_model(
            trans_y, S_ij_all1, S_i_obs, D_hat_i_all, Lambda_hat, weights_reps
        )
        beta_hat_by_country[c].append(b_hat.detach())
        beta_vars_by_country[c].append(b_vars.detach())
        # part2: correlation (ifrjob vs hinctnta among ifredu/hinctnta/ifrjob)
        corr_y = [select_data(r_, cols_names) for r_ in responses_all]
        rho_hat, rho_vars1 = corr_analysis_model(
            corr_y, S_ij_all1, S_i_obs, D_hat_i_all, Lambda_hat, weights_reps
        )
        rho_hat_by_country[c].append(rho_hat.detach())
        rho_vars_by_country[c].append(rho_vars1.detach())

# Aggregate: mean across reps for hat, MIN across reps for variance
# (matches post_analysis3 copy.py: .min(dim=2)[0])
n_part1 = 7
beta_hat_all  = torch.zeros(29, n_part1)
beta_vars_all = torch.zeros(29, n_part1)
rho_hat_all   = torch.zeros(29, 1)
rho_vars_all  = torch.zeros(29, 1)

for ci, c in enumerate(COUNTRY_NAMES):
    if not beta_hat_by_country[c]:
        continue
    b_stack = torch.stack(beta_hat_by_country[c], dim=0)   # (n_reps, 7)
    v_stack = torch.stack(beta_vars_by_country[c], dim=0)
    beta_hat_all[ci]  = b_stack.mean(dim=0)
    beta_vars_all[ci] = aggregate_variance(v_stack)
    r_stack = torch.stack(rho_hat_by_country[c], dim=0)
    rv_stack = torch.stack(rho_vars_by_country[c], dim=0)
    rho_hat_all[ci]  = r_stack.mean(dim=0).reshape(-1)[:1]
    rho_vars_all[ci] = aggregate_variance(rv_stack).reshape(-1)[:1]

# ---- complete-case (original) baselines ----
selected_cols = ["sofrdst", "sofrwrk", "sofrpr", "sofrprv",
                 "topinfr", "btminfr", "frprtpl",
                 "ifredu", "ifrjob", "hinctnta"]
indices = [cols_names.index(col) for col in selected_cols if col in cols_names]

ori_res = torch.zeros(29, 8)
ori_std = torch.zeros(29, 8)
for i in range(29):
    w = weights[weights[:, 0] == i, 1]
    ori_res[i, 0], ori_std[i, 0] = calcu_res_std_lt(TP1_ori[i][:, indices[0]], 1.5, w)
    ori_res[i, 1], ori_std[i, 1] = calcu_res_std_lt(TP1_ori[i][:, indices[1]], 1.5, w)
    ori_res[i, 2], ori_std[i, 2] = calcu_res_std_lt(TP1_ori[i][:, indices[2]], 1.5, w)
    ori_res[i, 3], ori_std[i, 3] = calcu_res_std_lt(TP1_ori[i][:, indices[3]], 1.5, w)
    ori_res[i, 4], ori_std[i, 4] = calcu_res_std_gt(TP1_ori[i][:, indices[4]], 0.45, w)
    ori_res[i, 5], ori_std[i, 5] = calcu_res_std_lt(TP1_ori[i][:, indices[5]], 0.35, w)
    obs = ~TP1_ori[i][:, indices[6]].isnan()
    ori_res[i, 6] = (TP1_ori[i][:, indices[6]] * w).nansum() / w[obs].sum() + 1.0
    ori_std[i, 6] = (
        TP1_ori[i][:, indices[6]] + 1.0 - ori_res[i, 6]
    ).square().nanmean().sqrt() * (
        w[obs].square().sum() / w[obs].sum().square()
    ).sqrt()
    ori_res[i, 7], ori_std[i, 7] = calculate_corr_var_complete_data(
        TP1_ori[i][:, indices[-2:]], w
    )

# ---- Plotting ----
os.makedirs(FIG_DIR, exist_ok=True)
part1_names = [
    "equality", "equity", "need", "entitlement",
    "top_income", "bottom_income", "political_procedural_justice",
]
part1_ylabels = [
    "Strongly supports equality",
    "Strongly supports equity",
    "Strongly supports need",
    "Strongly supports entitlement",
    "Top incomes unfairly high",
    "Bottom incomes unfairly low",
    "Procedural justice score",
]
for i in range(n_part1):
    plot_estimates_with_confidence_intervals7(
        beta_hat_all[:, i],
        beta_vars_all[:, i],
        ori_res[:, i],
        ori_std[:, i] * ori_std[:, i],   # variance (matches post_analysis3 copy.py call)
        part1_names[i],
        output_dir=FIG_DIR,
        ylabel=part1_ylabels[i],
    )

plot_estimates_with_confidence_intervals7(
    rho_hat_all.squeeze(),
    rho_vars_all.squeeze(),
    ori_res[:, 7],
    ori_std[:, 7],
    "job_chance_income_correlation",
    output_dir=FIG_DIR,
    ylabel="Correlation with family income",
)

# ---- numbers behind each figure (one CSV per figure) and the per-fit values ----
CSV_DIR = "csv_admissible"
os.makedirs(CSV_DIR, exist_ok=True)
for i in range(n_part1):
    pd.DataFrame({
        "country": COUNTRY_NAMES,
        "cc_estimate": ori_res[:, i].numpy(),
        "cc_se": ori_std[:, i].numpy(),
        "mi_estimate": beta_hat_all[:, i].numpy(),
        "mi_se": beta_vars_all[:, i].clamp(min=0).sqrt().numpy(),
        "n_fits": [len(beta_hat_by_country[c]) for c in COUNTRY_NAMES],
    }).to_csv(os.path.join(CSV_DIR, f"{part1_names[i]}.csv"), index=False)
_rows = []
for c in COUNTRY_NAMES:
    for r, b, v in zip(find_reps_for(c, *selected_dims[c]),
                       beta_hat_by_country[c], beta_vars_by_country[c]):
        for i in range(n_part1):
            _rows.append({"country": c, "fit": r, "quantity": part1_names[i],
                          "mi_estimate": float(b.reshape(-1)[i]),
                          "mi_variance": float(v.reshape(-1)[i])})
pd.DataFrame(_rows).to_csv(os.path.join(CSV_DIR, "per_fit_proportions.csv"), index=False)

# ---- Diagnostics: Kendall tau between beta_hat_all[:, 6] and ori_res[:, 6] ----
kendall_tau, p_value = stats.kendalltau(beta_hat_all[:, 6], ori_res[:, 6])
print(f"Kendall's tau (procedural justice, beta vs ori): "
      f"{kendall_tau:.3f} (p={p_value:.3f})")

beta_ranks = beta_hat_all[:, 6].numpy().argsort()
ori_ranks  = ori_res[:, 6].numpy().argsort()
n_same = (beta_ranks == ori_ranks).sum()
n_total = len(beta_ranks)
print(f"Same-rank elements: {n_same}/{n_total} ({100*n_same/n_total:.1f}%)")
rank_diff = abs(beta_ranks - ori_ranks)
print(f"Rank diff mean={np.mean(rank_diff):.2f}  median={np.median(rank_diff):.2f}  "
      f"max={int(np.max(rank_diff))}")

# ---- Missing rates per country (for the two key items used in correlation) ----
mr_df = pd.DataFrame({"cntry_names": COUNTRY_NAMES, "missing_rates": missing_rates})
print()
print("=== Missing rates (ifrjob OR hinctnta) ===")
print(mr_df.to_string(index=False))
print()
print(f"Figures saved to: {FIG_DIR}/")
