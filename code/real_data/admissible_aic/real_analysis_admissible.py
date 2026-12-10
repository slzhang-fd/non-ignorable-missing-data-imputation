"""Per-country fit + inference using AIC-min-among-admissible (K_1, K_2).

Mirrors real_data/real_analysis_aic.py exactly (Adam 6000 + MySA_Ruppert 3000,
then standalone infer with mis_copies=20, M=15000, thinning=1, thinning2=10,
then mean_analysis_model) but the (n_eta, n_xi) per country is now the
AIC-min-among-admissible config (under the 10:1 admissibility rule with the
(1,1) fallback for the 8 smallest-N countries), read from
per_country_selection/results_extension/summary_extension.pkl via
_per_country_dims.country_dims.

Usage:
    python real_analysis_admissible.py <country_idx> [rep_idx]

Output:
    res/{country}_K{n_eta}_{n_xi}_rep{rep_idx}.pkl
"""
# %%
import os  # noqa: F401
import pickle
import sys

import pandas
import torch

sys.path.append("../..")
sys.path.append("..")

from depend_funcs_ig_poly import (  # noqa: E402
    NonIgnorableImputerInfer_poly_reg,
    NonIgnorableImputerInfer_poly_reg_stand_alone,
    mean_analysis_model,
)
from _per_country_dims import COUNTRY_NAMES, country_dims  # noqa: E402

torch.set_default_tensor_type(torch.DoubleTensor)

# ---- task decoding ----
reps    = int(os.getenv("SLURM_ARRAY_TASK_ID", sys.argv[1]))
rep_idx = int(sys.argv[2]) if len(sys.argv) > 2 else 0
country = COUNTRY_NAMES[reps]
n_eta, n_xi = country_dims(reps)

print(f"country_idx={reps}  country={country}  rep_idx={rep_idx}  "
      f"(n_eta, n_xi)=({n_eta}, {n_xi})", flush=True)

torch.manual_seed(reps + rep_idx)

# ---- load data ----
with open("../response_xcov_data.csv") as f:
    responses = pandas.read_csv(f, header=0)
responses_subset = responses[responses["cntry"] == reps].iloc[:, 1:]
responses_subset_ts = torch.tensor(
    responses_subset.values[:, :20], dtype=torch.double)

n_responses = responses_subset_ts.shape[0]
n_cont = 10
n_bin  = 0
n_ord  = 10
n_items = n_cont + n_bin + n_ord
Mj = 4  # 0, 1, 2, 3, 4

x_covs = torch.randn(n_responses, 1)
x_covs[:, 0] = 1
# remove the last column due to co-linearity (matches real_analysis_aic.py)
x_covs1 = torch.tensor(responses_subset.values[:, 20:-1], dtype=torch.double)
n_covs1 = x_covs1.shape[1]

print(f"loaded {country}: N={n_responses}, n_covs1={n_covs1}", flush=True)

# %%
# set intercepts (matches real_analysis_aic.py)
B = torch.zeros(n_ord, Mj)
B[:, 0] = torch.logit(torch.tensor(1.0 / (Mj + 1))) + torch.randn(n_ord) * 0.1
for k in range(1, Mj):
    B[:, k] = torch.logit(torch.tensor((k + 1) / (Mj + 1)))
B[:, 1:] = B.diff(dim=1).log()
assert B.isfinite().all()

initial_values = {
    "log_sigma":       torch.zeros(n_cont),
    "W_alpha":         torch.zeros(n_items, 1),
    "W_beta":          torch.randn(n_items, n_eta).tril(),
    "B":               B.clone(),
    "W_gamma":         torch.zeros(n_items, 1) - 2.0,
    "W_zeta":          torch.randn(n_items, n_xi).tril(),
    "W_kappa":         torch.zeros(n_xi, n_eta),
    "W_coeff_eta":     torch.zeros(n_eta, n_covs1),
    "W_coeff_xi":      torch.zeros(n_xi, n_covs1),
    "continuous_cols": range(n_cont),
    "binary_cols":     range(n_cont, n_cont + n_bin),
    "ordinal_cols":    range(n_cont + n_bin, n_cont + n_bin + n_ord),
}
model = NonIgnorableImputerInfer_poly_reg(
    responses_subset_ts.clone(), x_covs.clone(), x_covs1.clone(), initial_values
)
# Adam 6000 + MySA_Ruppert 3000 -- same recipe as real_analysis_aic.py
model.fit(optimizer_choice="Adam", max_iter=6000, lr=0.01, fix_kappa=False)
model.fit(optimizer_choice="MySA_Ruppert", max_iter=3000, lr=0.01, fix_kappa=False)

w_alpha_mask = torch.ones(n_items, 1).bool()
w_alpha_mask[-n_ord:, 0] = False
w_beta_mask = torch.ones(n_items, n_eta).tril().bool()
w_zeta_mask = torch.ones(n_items, n_xi).tril().bool()
params_hat = torch.cat(
    [
        model.log_sigma.detach().clone(),
        model.W_alpha.detach()[w_alpha_mask].clone().flatten(),
        model.W_beta.detach()[w_beta_mask].clone().flatten(),
        model.B.detach().clone().flatten(),
        model.W_gamma.detach().clone().flatten(),
        model.W_zeta.detach()[w_zeta_mask].clone().flatten(),
        model.W_kappa.detach().clone().flatten(),
        model.W_coeff_eta.detach().clone().flatten(),
        model.W_coeff_xi.detach().clone().flatten(),
    ],
    dim=0,
)
# %% Check infer results
params_hat_all = {
    "log_sigma":       model.log_sigma.detach().clone(),
    "W_alpha":         model.W_alpha.detach().clone(),
    "W_beta":          model.W_beta.detach().clone(),
    "B":               model.B.detach().clone(),
    "W_gamma":         model.W_gamma.detach().clone(),
    "W_zeta":          model.W_zeta.detach().clone(),
    "W_kappa":         model.W_kappa.detach().clone(),
    "W_coeff_eta":     model.W_coeff_eta.detach().clone(),
    "W_coeff_xi":      model.W_coeff_xi.detach().clone(),
    "continuous_cols": range(n_cont),
    "binary_cols":     range(n_cont, n_cont + n_bin),
    "ordinal_cols":    range(n_cont + n_bin, n_cont + n_bin + n_ord),
}

model_infer = NonIgnorableImputerInfer_poly_reg_stand_alone(
    responses_subset_ts.clone(), x_covs.clone(), x_covs1.clone(), params_hat_all
)

(
    responses_all,
    S_ij_all1,
    S_i_obs,
    D_hat_i_all,
    Lambda_hat,
    I_obs_inv,
) = model_infer.infer(mis_copies=20, M=15000, thinning=1, thinning2=10)
params_vars  = Lambda_hat.diag() / n_responses
params_vars1 = I_obs_inv.diag()

# get analysis model results
beta_hat, beta_vars1 = mean_analysis_model(
    responses_all, S_ij_all1, S_i_obs, D_hat_i_all, Lambda_hat
)

# %% save
dst = f"res/{country}_K{n_eta}_{n_xi}_rep{rep_idx}.pkl"
with open(dst, "wb") as f:
    pickle.dump(
        [
            responses_all,
            S_ij_all1,
            S_i_obs,
            D_hat_i_all,
            Lambda_hat,
            params_vars,
            params_vars1,
            beta_hat,
            beta_vars1,
            params_hat,
            responses_subset_ts,
        ],
        f,
    )
print(f"saved {dst}", flush=True)
