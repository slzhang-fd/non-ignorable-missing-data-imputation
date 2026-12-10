"""Worker: full Bentler-feasible AIC/BIC sweep across all 29 ESS countries.

MNAR-only protocol: no MAR warm-up. Cold-start the full MNAR model
(W_kappa initialized at 0 inside random_initial_values; fix_kappa=False)
and run Adam for 6000 iterations. Followed by posterior-IS marginal
log-likelihood, then AIC and BIC.

Candidate grid (21 configs): (1,1), (2,1), (2,2), (3,1), (3,2), (4,1),
    (4,2), (5,1), (5,2), (6,1), (6,2), (7,1), (7,2), (8,1), (8,2),
    (9,1), (9,2), (10,1), (10,2), (11,1), (11,2).

Bentler feasibility filter: for each country, only configurations with
    N / nu_full(K1, K2) >= 5
are fitted. The (country_idx, config_idx) -> task_id mapping is built at
script startup from a flat list of (country, config) feasible pairs.

Country index follows the canonical 29-country alphabetical order:
    AT BE BG CH CY CZ DE DK EE ES FI FR GB HR HU IE IS IT LT LV ME NL NO
    PL PT RS SE SI SK
"""
import math
import os
import pickle
import sys
import time

import pandas as pd
import torch

sys.path.insert(0, "..")
sys.path.insert(0, "../..")
sys.path.insert(0, "../cv_5fold")

from depend_funcs_ig_poly import (  # noqa: E402
    NonIgnorableImputerInfer_poly_reg,
    NonIgnorableImputerInfer_poly_reg_stand_alone,
)
from _is_eval import marginal_loglik_posterior_IS  # noqa: E402
from _unpack import pack_params, unpack_params  # noqa: E402

torch.set_default_tensor_type(torch.DoubleTensor)

# --- Item / covariate layout (matches ESS application) ---
N_CONT, N_BIN, N_ORD = 10, 0, 10
N_ITEMS = N_CONT + N_BIN + N_ORD
N_COVS1 = 10
MJ      = 4

# --- 29 ESS countries in canonical alphabetical-code order ---
COUNTRY_NAMES = [
    "AT", "BE", "BG", "CH", "CY", "CZ", "DE", "DK", "EE",
    "ES", "FI", "FR", "GB", "HR", "HU", "IE", "IS", "IT",
    "LT", "LV", "ME", "NL", "NO", "PL", "PT", "RS", "SE",
    "SI", "SK",
]
# Country code == index in COUNTRY_NAMES (alphabetical), matches the
# integer `cntry` column of response_xcov_data.csv.

# --- 21-config candidate grid ---
N_ETA_ALL = [1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11]
N_XI_ALL  = [1, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2,  1,  2,  1,  2]
LABELS    = [f"({a},{b})" for a, b in zip(N_ETA_ALL, N_XI_ALL)]
N_CFG     = len(LABELS)

# --- Fit hyperparameters: MNAR-only Adam, 6000 iters ---
ADAM_LR        = 0.01
MNAR_MAX_ITER  = 6000

# --- IS hyperparameters (match recompute_loglik_IS.py) ---
M_BURN, M_GIBBS, M_IS, INFLATE = 500, 1000, 4000, 1.5

# Bentler-style observation-per-parameter threshold
BENTLER_THRESHOLD = 5.0


def nu_subst(K1: int) -> int:
    tril = N_ITEMS * K1 - K1 * (K1 - 1) // 2
    return N_CONT + (N_ITEMS - N_ORD) + tril + N_ORD * MJ + K1 * N_COVS1


def nu_md(K1: int, K2: int) -> int:
    tril = N_ITEMS * K2 - K2 * (K2 - 1) // 2
    return N_ITEMS + tril + K2 * K1 + K2 * N_COVS1


def nu_full(K1: int, K2: int) -> int:
    return nu_subst(K1) + nu_md(K1, K2)


def get_country_sample_sizes() -> dict:
    """N per country read once from the response CSV."""
    df = pd.read_csv("../response_xcov_data.csv")
    counts = df["cntry"].value_counts().sort_index()
    return {COUNTRY_NAMES[i]: int(counts[i]) for i in range(len(COUNTRY_NAMES))}


def build_task_list(N_per: dict):
    """Build a flat list of (country_idx, config_idx) tuples for all
    (country, config) pairs with Bentler ratio >= BENTLER_THRESHOLD."""
    tasks = []
    for ci, c in enumerate(COUNTRY_NAMES):
        for ri, (K1, K2) in enumerate(zip(N_ETA_ALL, N_XI_ALL)):
            if N_per[c] / nu_full(K1, K2) >= BENTLER_THRESHOLD:
                tasks.append((ci, ri))
    return tasks


def random_initial_values(n_eta: int, n_xi: int) -> dict:
    """Cold-start init matching model_selection_aic_refined.py:64-86 pattern.
    W_kappa is initialized at 0 (MAR-equivalent) but is unfrozen during the
    MNAR-only Adam fit (fix_kappa=False)."""
    B = torch.zeros(N_ORD, MJ)
    B[:, 0] = torch.logit(torch.tensor(1.0 / (MJ + 1))) + torch.randn(N_ORD) * 0.1
    for k in range(1, MJ):
        B[:, k] = torch.logit(torch.tensor((k + 1) / (MJ + 1)))
    B[:, 1:] = B.diff(dim=1).log()
    assert B.isfinite().all()
    return {
        "log_sigma":       torch.zeros(N_CONT),
        "W_alpha":         torch.zeros(N_ITEMS, 1),
        "W_beta":          torch.randn(N_ITEMS, n_eta).tril(),
        "B":               B.clone(),
        "W_gamma":         torch.zeros(N_ITEMS, 1) - 2.0,
        "W_zeta":          torch.randn(N_ITEMS, n_xi).tril(),
        "W_kappa":         torch.zeros(n_xi, n_eta),
        "W_coeff_eta":     torch.zeros(n_eta, N_COVS1),
        "W_coeff_xi":      torch.zeros(n_xi, N_COVS1),
        "continuous_cols": range(N_CONT),
        "binary_cols":     range(N_CONT, N_CONT + N_BIN),
        "ordinal_cols":    range(N_CONT + N_BIN, N_CONT + N_BIN + N_ORD),
    }


# ---- build the task list at startup ----
N_PER = get_country_sample_sizes()
TASKS = build_task_list(N_PER)
N_TASKS = len(TASKS)

# ---- task decoding ----
task_id = int(os.getenv("SLURM_ARRAY_TASK_ID",
                        sys.argv[1] if len(sys.argv) > 1 else "0"))
if not 0 <= task_id < N_TASKS:
    raise SystemExit(f"task_id={task_id} out of range [0, {N_TASKS})")

country_idx, config_idx = TASKS[task_id]
country = COUNTRY_NAMES[country_idx]
country_code = country_idx  # alphabetical index = country code in the CSV
n_eta = N_ETA_ALL[config_idx]
n_xi  = N_XI_ALL[config_idx]

print(f"task={task_id} of {N_TASKS}  country={country} ({country_idx}) "
      f"cfg={LABELS[config_idx]} (K1={n_eta}, K2={n_xi})", flush=True)

# ---- load real-data for this country ----
with open("../response_xcov_data.csv") as f:
    responses = pd.read_csv(f, header=0)

responses_subset = responses[responses["cntry"] == country_code].iloc[:, 1:]
N = responses_subset.shape[0]
responses_full = torch.tensor(responses_subset.values[:, :20], dtype=torch.double)
x_covs1_full   = torch.tensor(responses_subset.values[:, 20:-1], dtype=torch.double)
x_covs_full    = torch.ones(N, 1)
assert x_covs1_full.shape[1] == N_COVS1, \
    f"n_covs1 mismatch: got {x_covs1_full.shape[1]}, expected {N_COVS1}"
ratio = N / nu_full(n_eta, n_xi)
print(f"loaded {country}: N={N}, nu_full={nu_full(n_eta,n_xi)}, "
      f"Bentler N/nu={ratio:.2f}", flush=True)

# ---- cold-start init seed (deterministic per (country, config)) ----
init_seed = 1000 * country_idx + config_idx
torch.manual_seed(init_seed)
init_random = random_initial_values(n_eta=n_eta, n_xi=n_xi)

# ---- MNAR-only fit ----
print(f"--- MNAR fit (max_iter={MNAR_MAX_ITER}, fix_kappa=False) ---", flush=True)
torch.manual_seed(init_seed + 2)
model = NonIgnorableImputerInfer_poly_reg(
    responses_full.clone(), x_covs_full.clone(), x_covs1_full.clone(), init_random
)
t2 = time.time()
model.fit(optimizer_choice="Adam", max_iter=MNAR_MAX_ITER,
          lr=ADAM_LR, fix_kappa=False)
t3 = time.time()
mnar_losses = list(model.losses)
print(f"MNAR fit done in {t3 - t2:.1f}s  "
      f"first={mnar_losses[0]:.4f} last={mnar_losses[-1]:.4f}", flush=True)

# ---- IS marginal log-lik on full data with frozen params ----
params_flat = pack_params(model, n_eta=n_eta, n_xi=n_xi)
k_full = int(params_flat.numel())
params_dict = unpack_params(params_flat, n_eta=n_eta, n_xi=n_xi, n_covs1=N_COVS1)

torch.manual_seed(2000 * (config_idx + 1) + country_idx)
eval_model = NonIgnorableImputerInfer_poly_reg_stand_alone(
    responses_full.clone(), x_covs_full.clone(), x_covs1_full.clone(), params_dict
)
t4 = time.time()
ll_is, ess_med, ess_q10, ess_min = marginal_loglik_posterior_IS(
    eval_model, M_burn=M_BURN, M_gibbs=M_GIBBS, M_is=M_IS,
    c_inflate=INFLATE, seed=10000 * (config_idx + 1) + country_idx,
)
t5 = time.time()
print(f"IS eval done in {t5 - t4:.1f}s  ll_is={ll_is:.2f}  "
      f"ESS med/q10/min: {ess_med:.0f}/{ess_q10:.0f}/{ess_min:.0f}", flush=True)

aic = -2.0 * ll_is + 2.0 * k_full
bic = -2.0 * ll_is + k_full * math.log(N)
print(f"k_full={k_full}  AIC={aic:.2f}  BIC={bic:.2f}", flush=True)

# ---- save ----
dst = f"fits_extension/{country}_cfg_{config_idx}.pkl"
with open(dst, "wb") as f:
    pickle.dump({
        "country": country, "country_idx": country_idx,
        "country_code": country_code,
        "config_idx": config_idx, "config_label": LABELS[config_idx],
        "n_eta": n_eta, "n_xi": n_xi, "N": N,
        "k_full": k_full, "bentler_ratio": ratio,
        "ll_is": ll_is, "aic": aic, "bic": bic,
        "ess_med": ess_med, "ess_q10": ess_q10, "ess_min": ess_min,
        "mnar_losses": mnar_losses,
        "mnar_time_s": t3 - t2, "eval_time_s": t5 - t4,
        "init_seed": init_seed,
        "adam_lr": ADAM_LR,
        "mnar_max_iter": MNAR_MAX_ITER,
        "protocol": "mnar_only",
        "M_BURN": M_BURN, "M_GIBBS": M_GIBBS, "M_IS": M_IS, "INFLATE": INFLATE,
    }, f)
print(f"saved {dst}", flush=True)
