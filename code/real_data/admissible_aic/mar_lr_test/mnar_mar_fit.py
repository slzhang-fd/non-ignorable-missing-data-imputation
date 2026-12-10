"""Worker: paired MNAR + MAR fits per country at AIC-min-among-admissible (K1, K2).

Per task = one country. Runs both fits with the same protocol so the LR
test statistic 2 * (ll_MNAR - ll_MAR) is interpretable:

  Recipe (matches real_analysis_aic.py):
      Adam            6000 iters, lr=0.01
      MySA_Ruppert    3000 iters, lr=0.01

  - MAR fit  : fix_kappa=True  (W_kappa held at 0 throughout)
  - MNAR fit : fix_kappa=False (W_kappa starts at 0 then moves freely)

Both fits start from the *same* random initial values (same torch.manual_seed)
so any difference in final loss reflects optimization dynamics under the two
constraints, not an initialization shift.

After each fit, the marginal log-likelihood is estimated via posterior IS
(marginal_loglik_posterior_IS from cv_5fold/_is_eval.py:
M_burn=500, M_gibbs=1000, M_is=4000, c_inflate=1.5).

Output: paired_fits/{country}_K{k1}_{k2}_paired.pkl with both fits, IS
log-likelihoods, ESS diagnostics, loss trajectories, and the LR statistic.

Task indexing: SLURM_ARRAY_TASK_ID = country_idx in [0, 28].
"""
import math
import os
import pickle
import sys
import time

import pandas as pd
import torch

# Path layout: this file is in real_data/admissible_aic/mar_lr_test/
sys.path.insert(0, "..")             # admissible_aic/ (for _per_country_dims)
sys.path.insert(0, "../..")          # real_data/
sys.path.insert(0, "../../..")       # project root (depend_funcs_ig_poly)
sys.path.insert(0, "../../cv_5fold") # _is_eval, _unpack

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

# --- Fit hyperparameters (match real_analysis_aic.py: Adam + SA_Ruppert) ---
ADAM_LR        = 0.01
ADAM_MAX_ITER  = 6000
SA_MAX_ITER    = 3000

# --- IS hyperparameters (match fit_extension.py) ---
M_BURN, M_GIBBS, M_IS, INFLATE = 500, 1000, 4000, 1.5


def random_initial_values(n_eta: int, n_xi: int) -> dict:
    """Cold-start init -- matches fit_extension / real_analysis_aic.
    Caller must seed torch beforehand so the same call produces identical
    init across MNAR and MAR runs."""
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


def fit_and_eval(label: str, fix_kappa: bool,
                 responses, x_covs, x_covs1,
                 n_eta, n_xi, init_seed, eval_seed):
    """Cold-start two-stage fit (Adam + SA_Ruppert) at the given fix_kappa
    setting, then IS marginal log-lik. Returns dict with results."""
    print(f"--- {label} fit (Adam {ADAM_MAX_ITER} + SA_Ruppert {SA_MAX_ITER}, "
          f"fix_kappa={fix_kappa}) ---", flush=True)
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

    # IS marginal log-lik at the fitted params
    params_flat = pack_params(model, n_eta=n_eta, n_xi=n_xi)
    k_full      = int(params_flat.numel())
    params_dict = unpack_params(params_flat, n_eta=n_eta, n_xi=n_xi, n_covs1=N_COVS1)
    if fix_kappa:
        # Under MAR, W_kappa must remain 0.
        assert torch.allclose(params_dict["W_kappa"],
                              torch.zeros_like(params_dict["W_kappa"])), \
            (f"{label}: W_kappa not zero under fix_kappa=True: "
             f"max abs = {params_dict['W_kappa'].abs().max().item():.2e}")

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
        "label":        label,
        "k_full":       k_full,
        "ll":           ll,
        "ess_med":      ess_med,
        "ess_q10":      ess_q10,
        "ess_min":      ess_min,
        "losses_adam":  losses_adam,
        "losses_sa":    losses_sa,
        "fit_time_s":   t1 - t0,
        "eval_time_s":  t3 - t2,
        "init_seed":    init_seed,
        "eval_seed":    eval_seed,
    }


# ---- task decoding ----
task_id = int(os.getenv("SLURM_ARRAY_TASK_ID",
                        sys.argv[1] if len(sys.argv) > 1 else "0"))
if not 0 <= task_id <= 28:
    raise SystemExit(f"task_id={task_id} out of range [0, 28]")

country_idx = task_id
country     = COUNTRY_NAMES[country_idx]
n_eta, n_xi = country_dims(country_idx)
print(f"task={task_id}  country={country} ({country_idx})  "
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

# ---- shared init seed (same starting point for MAR and MNAR fits) ----
init_seed = 1000 * country_idx + n_eta * 100 + n_xi
eval_seed_mar  = 222222 * (country_idx + 1) + 1
eval_seed_mnar = 222222 * (country_idx + 1) + 2

# ---- MAR fit ----
t_start = time.time()
mar = fit_and_eval(
    "MAR", fix_kappa=True,
    responses=responses_full, x_covs=x_covs_full, x_covs1=x_covs1_full,
    n_eta=n_eta, n_xi=n_xi,
    init_seed=init_seed, eval_seed=eval_seed_mar,
)

# ---- MNAR fit ----
mnar = fit_and_eval(
    "MNAR", fix_kappa=False,
    responses=responses_full, x_covs=x_covs_full, x_covs1=x_covs1_full,
    n_eta=n_eta, n_xi=n_xi,
    init_seed=init_seed, eval_seed=eval_seed_mnar,
)
t_end = time.time()

# ---- LR statistic ----
lr_stat = 2.0 * (mnar["ll"] - mar["ll"])
df      = n_eta * n_xi
print(f"==== LR statistic: 2 * (ll_MNAR - ll_MAR) = {lr_stat:.3f}  "
      f"df={df}  (total task time {t_end - t_start:.0f}s) ====", flush=True)

# ---- save ----
dst = f"paired_fits/{country}_K{n_eta}_{n_xi}_paired.pkl"
with open(dst, "wb") as f:
    pickle.dump({
        "country":         country,
        "country_idx":     country_idx,
        "n_eta":           n_eta, "n_xi": n_xi,
        "N":               N,
        "mar":             mar,
        "mnar":            mnar,
        "lr_stat":         lr_stat,
        "df":              df,
        "total_time_s":    t_end - t_start,
        "ADAM_MAX_ITER":   ADAM_MAX_ITER,
        "SA_MAX_ITER":     SA_MAX_ITER,
        "ADAM_LR":         ADAM_LR,
        "M_BURN":          M_BURN,
        "M_GIBBS":         M_GIBBS,
        "M_IS":            M_IS,
        "INFLATE":         INFLATE,
        "protocol":        "paired_adam_sa_mar_then_mnar",
    }, f)
print(f"saved {dst}", flush=True)
