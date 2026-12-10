# Simulation 4 — Data Generation (20% missingness variant)
# Generate data from factor model with outcome-dependent MNAR mechanism
# (missingness depends on the first continuous outcome, which is itself
# subject to missingness, making the mechanism genuinely MNAR)
# Save data to data4/ for use by simu4_1.py and simu4_2.py
# %% import libraries
import os
import pickle
import sys

import torch

sys.path.append("../")

# Specify the number of responses, items, factors, and covariates
n_responses = 5000
n_cont = 5
n_bin = 5
n_items = n_cont + n_bin
n_eta = 2
n_covs = 1
torch.set_default_dtype(torch.float64)

torch.manual_seed(0)
measurement_sigma = 0.5
W_alpha = torch.randn(n_items, n_covs)
W_beta = (torch.rand(n_items, n_eta) + 0.5).tril()

# MNAR parameters: missingness depends on the first continuous outcome variable
# Target ~20% missing per column
ref_col = 0
gamma_0 = torch.randn(n_items) * 0.1 - 1.95
gamma_1 = torch.randn(n_items).abs() * 0.1 + 0.3

x_covs = torch.randn(n_responses, n_covs)
x_covs[:, 0] = 1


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
    return responses, responses_masked


reps = int(os.getenv("SLURM_ARRAY_TASK_ID"))
torch.manual_seed(reps)
responses, responses_masked = generate_outcome_dependent_mnar_data(
    x_covs, measurement_sigma, W_alpha, W_beta, gamma_0, gamma_1, ref_col, n_cont, n_bin
)

# remove rows where all variables are missing
valid_rows = (~responses_masked.isnan()).sum(dim=1) > 0
responses_masked = responses_masked[valid_rows]
x_covs_out = x_covs[valid_rows].clone()

n_responses_actual = responses_masked.shape[0]
print(f"Rep {reps}: n={n_responses_actual}, "
      f"overall missing rate={responses_masked.isnan().float().mean().item():.4f}")

os.makedirs("data4", exist_ok=True)
with open("data4/data_" + str(reps) + ".pkl", "wb") as f:
    pickle.dump(
        {
            "responses_masked": responses_masked,
            "x_covs": x_covs_out,
        },
        f,
    )
print(f"Data saved to data4/data_{reps}.pkl")
