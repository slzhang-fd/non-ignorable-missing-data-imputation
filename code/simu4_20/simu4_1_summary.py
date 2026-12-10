# Simulation 4-1 Summary (20% missingness variant)
# Summarize results from fitting the ignorable model
# to outcome-dependent MNAR data
# %%
import sys

sys.path.append("../")
sys.path.append("../simu_revision/notmiwae_study4")

from summary_io import save_replicate_summary
from s4_data import true_means  # exact population means of Study IV
import pickle

import torch


params_hat_all = []
params_vars_all = []
params_vars_all1 = []
beta_hat_all = []
beta_sd_all1 = []

subtract = []

for reps in [i for i in range(100) if i not in subtract]:
    with open("res/simu4_1_res_" + str(reps + 1) + ".pkl", "rb") as f:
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
            _,
        ) = pickle.load(f)
        params_hat_all.append(params_hat.detach())
        params_vars_all.append(params_vars.detach())
        params_vars_all1.append(params_vars1.detach())
        beta_hat_all.append(beta_hat.detach())
        beta_sd_all1.append(beta_vars1.detach().sqrt())

analysis_index = 1

n_responses = 5000
n_cont = 5
n_bin = 5
n_items = n_cont + n_bin
n_eta = 2
n_covs = 1
torch.set_default_dtype(torch.float64)
w_beta_mask = torch.ones((n_items, n_eta)).tril().bool()

torch.set_printoptions(sci_mode=False)
estimated_mat = torch.stack(params_hat_all)
estimated_mat[:, -w_beta_mask.sum():] = torch.abs(
    estimated_mat[:, -w_beta_mask.sum():]
)

# %% Reconstruct true parameters (ignorable model only has sigma, alpha, beta)
torch.manual_seed(0)
measurement_sigma = 0.5
W_alpha = torch.randn(n_items, n_covs)
W_beta = (torch.rand(n_items, n_eta) + 0.5).tril()
w_beta_mask = torch.ones(W_beta.shape).tril().bool()
# MNAR parameters (for data generation truth — must match simu4_gen.py)
ref_col = 0  # first continuous variable
gamma_0 = torch.randn(n_items) * 0.1 - 1.95
gamma_1 = torch.randn(n_items).abs() * 0.1 + 0.3

x_covs = torch.randn(n_responses, n_covs)
x_covs[:, 0] = 1

params_true = torch.cat(
    [
        torch.full((n_cont,), measurement_sigma).log(),
        W_alpha.flatten(),
        W_beta[w_beta_mask].flatten(),
    ],
    dim=0,
)
data_x = params_true
data_y = estimated_mat.mean(0)
# Create sub-ranges
ranges = [
    (0, n_cont),
    (n_cont, n_cont + n_items * n_covs),
    (n_cont + n_items * n_covs, n_cont + n_items * n_covs + w_beta_mask.sum()),
]

# %% point estimation for the analysis model
##########################################################################################


def generate_outcome_dependent_mnar_data(
    x_covs, measurement_sigma, W_alpha, W_beta, gamma_0, gamma_1, ref_col, n_cont, n_bin
):
    """Generate factor model data with outcome-dependent MNAR mechanism.

    P(z_j = 0 | y) = sigmoid(gamma_0[j] + gamma_1[j] * y[ref_col])
    y[ref_col] is itself subject to missingness -> genuinely MNAR.
    """
    n_responses, _ = x_covs.shape
    n_items, n_eta = W_beta.shape
    continuous_cols = torch.arange(n_cont)
    binary_cols = torch.arange(n_cont, n_cont + n_bin)

    eta = torch.randn(n_responses, n_eta)
    responses = x_covs @ W_alpha.T + eta @ W_beta.T
    responses[:, continuous_cols] += (
        torch.randn(n_responses, n_cont) * measurement_sigma
    )
    responses[:, binary_cols] = torch.bernoulli(
        torch.sigmoid(responses[:, binary_cols])
    )

    linear_pred = (
        gamma_0.unsqueeze(0)
        + gamma_1.unsqueeze(0) * responses[:, ref_col].unsqueeze(1)
    )
    mask = torch.rand(n_responses, n_items) < torch.sigmoid(linear_pred)
    responses_masked = torch.where(mask, torch.tensor(float("nan")), responses)
    return responses, responses_masked  # noqa: E402


NN = int(1e6)
responses_ps, _ = generate_outcome_dependent_mnar_data(
    torch.ones(NN, 1),
    measurement_sigma,
    W_alpha,
    W_beta,
    gamma_0,
    gamma_1,
    ref_col,
    n_cont,
    n_bin,
)
analysis_params_true = responses_ps.mean(0)

# %% Save the per-replicate estimates, standard errors and true values.
# code/figures/simulation_figures.py draws the figures of the paper from this file.
save_replicate_summary(
    "studyIV1",
    analysis_index,
    torch.stack(beta_hat_all),
    torch.stack(beta_sd_all1),
    analysis_params_true,
    true_values_exact=true_means(),
)
