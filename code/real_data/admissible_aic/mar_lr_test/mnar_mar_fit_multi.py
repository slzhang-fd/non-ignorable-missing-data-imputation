"""Worker: multi-start paired MNAR + MAR fits for the 14 non-rejected countries.

After the first paired_fits/ round, 14 countries did not reject MAR
(p >= 0.05); among these, FI showed a catastrophic negative LR (-369),
indicating MNAR Adam-then-SA_Ruppert converged to a worse local optimum
than the MAR side. To eliminate this local-convergence ambiguity, we
rerun each non-rejected country 5 times with different random init seeds.
The aggregator (compute_lr_test.py) then takes:
    best ll_MNAR over the 5 reps
    best ll_MAR  over the 5 reps
as the proper MLEs.

Recipe per fit (same both sides as mnar_mar_fit.py):
    Adam            6000 iters, lr=0.01
    MySA_Ruppert    3000 iters, lr=0.01

Task indexing:
    task_id in [0, 69]
    country_select_idx = task_id // 5    in [0, 14)  -> NON_REJ_COUNTRIES
    rep_idx            = task_id %  5    in [0, 5)

Output: paired_fits_multi/{country}_K{k1}_{k2}_rep{rep_idx}.pkl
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

# --- Fit hyperparameters ---
ADAM_LR        = 0.01
ADAM_MAX_ITER  = 6000
SA_MAX_ITER    = 3000

# --- IS hyperparameters ---
M_BURN, M_GIBBS, M_IS, INFLATE = 500, 1000, 4000, 1.5

# --- Non-rejected countries from the first paired-fits LR test (p >= 0.05) ---
# Order doesn't matter, but kept alphabetical-code for consistency.
NON_REJ_NAMES = [
    "CY", "DE", "DK", "ES", "FI", "GB", "HU", "IS",
    "LV", "NO", "PL", "PT", "RS", "SK",
]
NON_REJ_COUNTRIES = [COUNTRY_NAMES.index(c) for c in NON_REJ_NAMES]
assert len(NON_REJ_COUNTRIES) == 14, f"Expected 14, got {len(NON_REJ_COUNTRIES)}"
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
    print(f"--- {label} fit (Adam {ADAM_MAX_ITER} + SA_Ruppert {SA_MAX_ITER}, "
          f"fix_kappa={fix_kappa}, init_seed={init_seed}) ---", flush=True)
    torch.manual_seed(init_seed)
    init = random_initial_values(n_eta=n_eta, n_xi=n_xi)
    torch.manual_seed(init_seed + 2)
    model = NonIgnorableImputerInfer_poly_reg(
        responses.clone(), x_covs.clone(), x_covs1.clone(), init
    )
    t0 = time.time()
    model.fit(optimizer_choice="Adam", max_iter=ADAM_MAX_ITER,
              lr=ADAM_LR, fix_kappa=fix_kappa)
    losses_adam = list(model.losses)
    model.fit(optimizer_choice="MySA_Ruppert", max_iter=SA_MAX_ITER,
              lr=ADAM_LR, fix_kappa=fix_kappa)
    t1 = time.time()
    losses_sa = list(model.losses)[len(losses_adam):]
    print(f"{label} fit done in {t1 - t0:.1f}s  "
          f"Adam first/last={losses_adam[0]:.4f}/{losses_adam[-1]:.4f}  "
          f"SA first/last={losses_sa[0]:.4f}/{losses_sa[-1]:.4f}", flush=True)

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
        "losses_sa":   losses_sa,
        "fit_time_s":  t1 - t0,
        "eval_time_s": t3 - t2,
        "init_seed":   init_seed,
        "eval_seed":   eval_seed,
    }


# ---- task decoding ----
task_id = int(os.getenv("SLURM_ARRAY_TASK_ID",
                        sys.argv[1] if len(sys.argv) > 1 else "0"))
N_TASKS = len(NON_REJ_COUNTRIES) * N_REPS_PER_COUNTRY
if not 0 <= task_id < N_TASKS:
    raise SystemExit(f"task_id={task_id} out of range [0, {N_TASKS})")

country_select_idx = task_id // N_REPS_PER_COUNTRY
rep_idx            = task_id %  N_REPS_PER_COUNTRY
country_idx        = NON_REJ_COUNTRIES[country_select_idx]
country            = COUNTRY_NAMES[country_idx]
n_eta, n_xi        = country_dims(country_idx)
print(f"task={task_id} of {N_TASKS}  country_select={country_select_idx}  "
      f"rep={rep_idx}  country={country} ({country_idx})  "
      f"(K1, K2)=({n_eta}, {n_xi})", flush=True)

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

# ---- per-rep init seed: different from rep_idx=0 done in mnar_mar_fit.py
# (mnar_mar_fit.py used 1000 * country_idx + n_eta * 100 + n_xi).
init_seed       = 7_000_000 + 1000 * country_idx + 10000 * (rep_idx + 1) + n_eta * 100 + n_xi
eval_seed_mar   = 8_000_000 + 1000 * country_idx + 10000 * (rep_idx + 1) + 1
eval_seed_mnar  = 8_000_000 + 1000 * country_idx + 10000 * (rep_idx + 1) + 2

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
print(f"==== LR (this rep): 2 * (ll_MNAR - ll_MAR) = {lr_stat:.3f}  "
      f"df={df}  (total task time {t_end - t_start:.0f}s) ====", flush=True)

dst = f"paired_fits_multi/{country}_K{n_eta}_{n_xi}_rep{rep_idx}.pkl"
with open(dst, "wb") as f:
    pickle.dump({
        "country":       country,
        "country_idx":   country_idx,
        "n_eta":         n_eta, "n_xi": n_xi,
        "N":             N,
        "rep_idx":       rep_idx,
        "mar":           mar,
        "mnar":          mnar,
        "lr_stat":       lr_stat,
        "df":            df,
        "total_time_s":  t_end - t_start,
        "ADAM_MAX_ITER": ADAM_MAX_ITER,
        "SA_MAX_ITER":   SA_MAX_ITER,
        "ADAM_LR":       ADAM_LR,
        "M_BURN":        M_BURN,
        "M_GIBBS":       M_GIBBS,
        "M_IS":          M_IS,
        "INFLATE":       INFLATE,
        "protocol":      "paired_multi_start_adam_sa",
    }, f)
print(f"saved {dst}", flush=True)
