"""Worker: extended paired MNAR + MAR fits for the 11 still-non-rejected countries.

After the multi-start round (paired_fits_multi/), 11 countries still did not
reject MAR. To rule out residual optimization / Monte-Carlo noise as the cause
of non-rejection, we run another 5 paired fits per country with:

  - LONGER Adam: 15000 iters (vs 6000 in the previous rounds)
  - NO MySA_Ruppert (the SA stage doesn't help further when Adam is well-converged
    and adds noise via Polyak averaging when latents are nearly Gaussian)
  - LONGER IS Monte Carlo: M_burn=1000, M_gibbs=2000, M_is=10000
    (vs 500/1000/4000 -- 2.5x more posterior samples and 2x burn-in)
  - c_inflate=1.5 (unchanged)

The aggregator (compute_lr_test.py) takes the best ll over ALL available
runs (paired_fits_extended + paired_fits_multi) per side for these 11
countries to obtain the cleanest possible MLE.

Task indexing:
    task_id in [0, 54]
    country_select_idx = task_id // 5    in [0, 11)  -> NON_REJ_11
    rep_idx            = task_id %  5    in [0, 5)

Output: paired_fits_extended/{country}_K{k1}_{k2}_rep{rep_idx}.pkl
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
sys.path.insert(0, "../../..")
sys.path.insert(0, "../../cv_5fold")

from depend_funcs_ig_poly import (  # noqa: E402
    NonIgnorableImputerInfer_poly_reg,
    NonIgnorableImputerInfer_poly_reg_stand_alone,
)
from _is_eval import marginal_loglik_posterior_IS  # noqa: E402
from _unpack import pack_params, unpack_params  # noqa: E402
from _per_country_dims import COUNTRY_NAMES, country_dims  # noqa: E402

torch.set_default_tensor_type(torch.DoubleTensor)

# --- Item / covariate layout ---
N_CONT, N_BIN, N_ORD = 10, 0, 10
N_ITEMS = N_CONT + N_BIN + N_ORD
N_COVS1 = 10
MJ      = 4

# --- Fit hyperparameters: LONGER Adam, no MySA_Ruppert ---
ADAM_LR        = 0.01
ADAM_MAX_ITER  = 15000

# --- IS hyperparameters: LONGER MC ---
M_BURN, M_GIBBS, M_IS, INFLATE = 1000, 2000, 10000, 1.5

# --- 11 still-non-rejected countries (after multi-start round) ---
NON_REJ_11_NAMES = [
    "CY", "DK", "ES", "FI", "GB", "HU", "IS", "LV", "NO", "PL", "RS",
]
NON_REJ_11 = [COUNTRY_NAMES.index(c) for c in NON_REJ_11_NAMES]
assert len(NON_REJ_11) == 11
N_REPS_PER_COUNTRY = 5


def random_initial_values(n_eta: int, n_xi: int) -> dict:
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


def fit_and_eval(label, fix_kappa, responses, x_covs, x_covs1,
                 n_eta, n_xi, init_seed, eval_seed):
    print(f"--- {label} fit (Adam {ADAM_MAX_ITER}, NO SA, fix_kappa={fix_kappa}, "
          f"init_seed={init_seed}) ---", flush=True)
    torch.manual_seed(init_seed)
    init = random_initial_values(n_eta=n_eta, n_xi=n_xi)
    torch.manual_seed(init_seed + 2)
    model = NonIgnorableImputerInfer_poly_reg(
        responses.clone(), x_covs.clone(), x_covs1.clone(), init
    )
    t0 = time.time()
    model.fit(optimizer_choice="Adam", max_iter=ADAM_MAX_ITER,
              lr=ADAM_LR, fix_kappa=fix_kappa)
    t1 = time.time()
    losses_adam = list(model.losses)
    print(f"{label} fit done in {t1 - t0:.1f}s  "
          f"Adam first/last={losses_adam[0]:.4f}/{losses_adam[-1]:.4f}",
          flush=True)

    params_flat = pack_params(model, n_eta=n_eta, n_xi=n_xi)
    k_full      = int(params_flat.numel())
    params_dict = unpack_params(params_flat, n_eta=n_eta, n_xi=n_xi, n_covs1=N_COVS1)
    if fix_kappa:
        assert torch.allclose(params_dict["W_kappa"],
                              torch.zeros_like(params_dict["W_kappa"]))

    torch.manual_seed(eval_seed)
    eval_model = NonIgnorableImputerInfer_poly_reg_stand_alone(
        responses.clone(), x_covs.clone(), x_covs1.clone(), params_dict
    )
    t2 = time.time()
    ll, ess_med, ess_q10, ess_min = marginal_loglik_posterior_IS(
        eval_model, M_burn=M_BURN, M_gibbs=M_GIBBS, M_is=M_IS,
        c_inflate=INFLATE, seed=eval_seed,
    )
    t3 = time.time()
    print(f"{label} IS eval done in {t3 - t2:.1f}s  ll={ll:.2f}  "
          f"ESS med/q10/min: {ess_med:.0f}/{ess_q10:.0f}/{ess_min:.0f}",
          flush=True)
    return {
        "label":       label,
        "k_full":      k_full,
        "ll":          ll,
        "ess_med":     ess_med, "ess_q10": ess_q10, "ess_min": ess_min,
        "losses_adam": losses_adam,
        "fit_time_s":  t1 - t0,
        "eval_time_s": t3 - t2,
        "init_seed":   init_seed,
        "eval_seed":   eval_seed,
    }


# ---- task decoding ----
task_id = int(os.getenv("SLURM_ARRAY_TASK_ID",
                        sys.argv[1] if len(sys.argv) > 1 else "0"))
N_TASKS = len(NON_REJ_11) * N_REPS_PER_COUNTRY
if not 0 <= task_id < N_TASKS:
    raise SystemExit(f"task_id={task_id} out of range [0, {N_TASKS})")

country_select_idx = task_id // N_REPS_PER_COUNTRY
rep_idx            = task_id %  N_REPS_PER_COUNTRY
country_idx        = NON_REJ_11[country_select_idx]
country            = COUNTRY_NAMES[country_idx]
n_eta, n_xi        = country_dims(country_idx)
print(f"task={task_id} of {N_TASKS}  country={country} ({country_idx})  "
      f"rep={rep_idx}  K=({n_eta},{n_xi})", flush=True)

# ---- load data ----
with open("../../response_xcov_data.csv") as f:
    responses = pd.read_csv(f, header=0)
responses_subset = responses[responses["cntry"] == country_idx].iloc[:, 1:]
N = responses_subset.shape[0]
responses_full = torch.tensor(responses_subset.values[:, :20], dtype=torch.double)
x_covs1_full   = torch.tensor(responses_subset.values[:, 20:-1], dtype=torch.double)
x_covs_full    = torch.ones(N, 1)
assert x_covs1_full.shape[1] == N_COVS1
print(f"loaded {country}: N={N}", flush=True)

# ---- per-rep seeds: large offset so they don't collide with multi or paired1 ----
init_seed       = 17_000_000 + 1000 * country_idx + 10000 * (rep_idx + 1) + n_eta * 100 + n_xi
eval_seed_mar   = 18_000_000 + 1000 * country_idx + 10000 * (rep_idx + 1) + 1
eval_seed_mnar  = 18_000_000 + 1000 * country_idx + 10000 * (rep_idx + 1) + 2

# ---- MAR ----
t_start = time.time()
mar = fit_and_eval(
    "MAR", fix_kappa=True,
    responses=responses_full, x_covs=x_covs_full, x_covs1=x_covs1_full,
    n_eta=n_eta, n_xi=n_xi,
    init_seed=init_seed, eval_seed=eval_seed_mar,
)
# ---- MNAR ----
mnar = fit_and_eval(
    "MNAR", fix_kappa=False,
    responses=responses_full, x_covs=x_covs_full, x_covs1=x_covs1_full,
    n_eta=n_eta, n_xi=n_xi,
    init_seed=init_seed, eval_seed=eval_seed_mnar,
)
t_end = time.time()

lr_stat = 2.0 * (mnar["ll"] - mar["ll"])
df      = n_eta * n_xi
print(f"==== LR (this rep): 2*(ll_MNAR - ll_MAR) = {lr_stat:.3f}  df={df}  "
      f"(total task time {t_end - t_start:.0f}s) ====", flush=True)

dst = f"paired_fits_extended/{country}_K{n_eta}_{n_xi}_rep{rep_idx}.pkl"
with open(dst, "wb") as f:
    pickle.dump({
        "country":       country, "country_idx": country_idx,
        "n_eta":         n_eta, "n_xi": n_xi, "N": N,
        "rep_idx":       rep_idx,
        "mar":           mar,
        "mnar":          mnar,
        "lr_stat":       lr_stat,
        "df":            df,
        "total_time_s":  t_end - t_start,
        "ADAM_MAX_ITER": ADAM_MAX_ITER, "ADAM_LR": ADAM_LR,
        "M_BURN":        M_BURN, "M_GIBBS": M_GIBBS, "M_IS": M_IS, "INFLATE": INFLATE,
        "protocol":      "paired_extended_adam15000_is10000_noSA",
    }, f)
print(f"saved {dst}", flush=True)
