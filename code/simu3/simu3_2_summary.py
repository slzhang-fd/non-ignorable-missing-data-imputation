# Summary of Simulation Study III, ignorable model (Figures S10 and S11): reads the result files of
# the 100 replicates, computes the true values by Monte Carlo and writes the estimates,
# standard errors and true values to output/simulation_summaries/.
# N_ETA=1 or 4 selects the fitted model. ANALYSIS_INDEX=1 gives the marginal means,
# ANALYSIS_INDEX=2 the conditional means.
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
from simu_graphical_depends import generate_graphical_mixed_y
from summary_io import save_replicate_summary

params_hat_all = []
params_vars_all = []
params_vars_all1 = []
beta_hat_all = []
beta_sd_all1 = []

subtract = []


# 1 = marginal means (stored by the driver), 2 = conditional means given the last binary item
analysis_index = int(os.getenv("ANALYSIS_INDEX", "1"))
# K_1 of the fitted imputation model whose results are summarised: 1 or 4
fit_tag = os.getenv("N_ETA", "1") + "f"

for reps in [i for i in range(100) if i not in subtract]:
    with open("res4/res_" + fit_tag + "_redo2_" + str(reps + 1) + ".pkl", "rb") as f:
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


# %% point estimation for the analysis model
##########################################################################################

NN = int(1e6)
with open("params.pkl", "rb") as f:
    S_cont, S_bin = pickle.load(f)

n_cont = S_cont.shape[0]
n_bin = S_bin.shape[0]
n_items = n_cont + n_bin

measurement_sigma = 0.5

torch.manual_seed(0)  # the true values are computed by Monte Carlo; the seed fixes them
responses_ps = generate_graphical_mixed_y(
    S_cont.float(), measurement_sigma, S_bin.float(), NN
)

if analysis_index == 1:
    analysis_params_true = responses_ps.mean(0)
elif analysis_index == 2:
    ## conditional mean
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
    "studyIII_ign_" + fit_tag,
    analysis_index,
    torch.stack(beta_hat_all),
    torch.stack(beta_sd_all1),
    analysis_params_true,
)
