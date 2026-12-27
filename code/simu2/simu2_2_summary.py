# Summary of Simulation Study II-2 (Figure 3 bottom, Figure S8): reads the result files of the 100 replicates,
# computes the true values by Monte Carlo and writes the estimates, standard errors and
# true values to output/simulation_summaries/studyII2.json.
# ANALYSIS_INDEX=1 gives the marginal means, ANALYSIS_INDEX=2 the conditional means.
# %%
import os
import pickle

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import sys

sys.path.append("../")

from depend_funcs_ignorable import (
    generate_non_ignorable_mixed_data,
    cond_mean_analysis_model,
)
from summary_io import save_replicate_summary

# cond_mean_analysis_model,


params_hat_all = []
params_vars_all = []
params_vars_all1 = []
beta_hat_all = []
beta_sd_all1 = []

subtract = []

# 1 = marginal means (stored by the driver), 2 = conditional means given the last binary item
analysis_index = int(os.getenv("ANALYSIS_INDEX", "1"))

for reps in [i for i in range(100) if i not in subtract]:
    with open("res22/res_redo2_" + str(reps + 1) + ".pkl", "rb") as f:
        (
            responses_all,
            S_ij_all1,
            S_i_obs,
            D_hat_i_all,
            Lambda_hat,
            params_hat,
            params_vars,
            params_vars1,
            beta_hat,
            beta_vars1,
            responses_masked,
        ) = pickle.load(f)
        params_hat_all.append(params_hat.detach())
        params_vars_all.append(params_vars.detach())
        params_vars_all1.append(params_vars1.detach())
        if analysis_index == 2:
            beta_hat, beta_vars1 = cond_mean_analysis_model(
                responses_all, S_ij_all1, S_i_obs, D_hat_i_all, Lambda_hat
            )
        beta_hat_all.append(beta_hat.detach())
        beta_sd_all1.append(beta_vars1.detach().sqrt())


# %%
n_responses = responses_masked.shape[0]
n_cont = 10  # previously 15
n_bin = 10  # previously 5
n_items = n_cont + n_bin
n_eta = 4
n_xi = 1
n_covs = 1
torch.set_default_tensor_type(torch.DoubleTensor)

torch.set_printoptions(sci_mode=False)
torch.manual_seed(0)
measurement_sigma = 0.5
W_alpha = torch.randn(n_items, n_covs)
W_beta = (torch.rand(n_items, n_eta) + 0.5).tril()
w_beta_mask = torch.ones(W_beta.shape).tril().bool()
W_gamma = torch.randn(n_items, n_covs) * 0.5 - 3.0  # previously -2.0
W_zeta = (torch.rand(n_items, n_xi) + 0.2).tril()
w_zeta_mask = torch.ones(W_zeta.shape).tril().bool()
W_kappa = torch.rand(n_xi, n_eta) + 1.0  # previously * 0.5 + 0.01
w_kappa_mask = W_kappa > 0


params_true = torch.cat(
    [
        torch.full((n_cont,), measurement_sigma).log(),
        W_alpha.flatten(),
        W_beta[w_beta_mask].flatten(),
        W_gamma.flatten(),
        W_zeta[w_zeta_mask].flatten(),
        W_kappa[w_kappa_mask].flatten(),
    ],
    dim=0,
)
# Create sub-ranges
ranges = [
    (0, n_cont),
    (n_cont, n_cont + n_items * n_covs),
    (n_cont + n_items * n_covs, n_cont + n_items * n_covs + w_beta_mask.sum()),
    (
        n_cont + n_items * n_covs + w_beta_mask.sum(),
        n_cont + n_items * n_covs + w_beta_mask.sum() + n_items * n_covs,
    ),
    (
        n_cont + n_items * n_covs + w_beta_mask.sum() + n_items * n_covs,
        n_cont
        + n_items * n_covs
        + w_beta_mask.sum()
        + n_items * n_covs
        + w_zeta_mask.sum(),
    ),
    (
        n_cont
        + n_items * n_covs
        + w_beta_mask.sum()
        + n_items * n_covs
        + w_zeta_mask.sum(),
        n_cont
        + n_items * n_covs
        + w_beta_mask.sum()
        + n_items * n_covs
        + w_zeta_mask.sum()
        + w_kappa_mask.sum(),
    ),
]
estimated_mat = torch.stack(params_hat_all)
estimated_mat[:, ranges[2][0] : ranges[2][1]] = torch.abs(
    estimated_mat[:, ranges[2][0] : ranges[2][1]]
)
estimated_mat[:, ranges[4][0] : ranges[4][1]] = torch.abs(
    estimated_mat[:, ranges[4][0] : ranges[4][1]]
)
estimated_mat[:, ranges[5][0] : ranges[5][1]] = torch.abs(
    estimated_mat[:, ranges[5][0] : ranges[5][1]]
)

# %% point estimation for the imputation model parameters
##########################################################################################
# Specifiy the number of responses, items, factors, and covariates


# %%
# boxplot for
# # %% inference for the imputation model parameters
# ##########################################################################################
# # empirical and estimated SD of imputation model parameters
# lower_percentile, upper_percentile = torch.quantile(
#     estimated_mat, 0.001
# ), torch.quantile(estimated_mat, 1.0)


# %% coverage for the imputation model parameters


# %% point estimation for the analysis model
##########################################################################################
NN = int(1e6)
responses_ps, _ = generate_non_ignorable_mixed_data(
    torch.ones(NN, 1),
    measurement_sigma,
    W_alpha,
    W_beta,
    W_gamma,
    W_zeta,
    W_kappa,
    n_cont,
    n_bin,
)
## mean analysis model
if analysis_index == 1:
    analysis_params_true = responses_ps.mean(0)
elif analysis_index == 2:
    # conditional mean analysis model
    analysis_params_true = torch.zeros(n_items * 2 - 2)
    analysis_params_true[: (n_items - 1)] = responses_ps[
        responses_ps[:, -1] == 0, :-1
    ].mean(0)
    analysis_params_true[(n_items - 1) :] = (
        responses_ps[responses_ps[:, -1] == 1, :-1].mean(0)
        - analysis_params_true[: (n_items - 1)]
    )

# %% Save the per-replicate estimates, standard errors and true values.
# code/figures/simulation_figures.py draws the figures of the paper from this file.
save_replicate_summary(
    "studyII2",
    analysis_index,
    torch.stack(beta_hat_all),
    torch.stack(beta_sd_all1),
    analysis_params_true,
)
