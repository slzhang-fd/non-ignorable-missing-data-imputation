# ESS model refitted with kappa held fixed (Supplement D.10, Table S12).
# MODE sets the value of kappa:
#   zero     kappa = 0; seed and starting values of the main fit with the same country and fit number;
#   double   kappa fixed at twice the estimate of that main fit; the other parameters start from its estimates;
#   times5   kappa fixed at five times that estimate; otherwise as double.
# All other parameters are estimated as in admissible_aic/real_analysis_admissible.py (same seed, iterations and
# imputation step). The rows and columns of kappa are removed from the observed information before it is
# inverted, and the saved D_hat_i_all and Lambda_hat have zeros in the kappa positions, so the scripts that read
# a fit give the standard errors of the model with kappa fixed.
#     python fit_fixed_kappa.py MODE COUNTRY_IDX FIT        (run_fit.sh submits the 29 countries as an array)
# Reads ../response_xcov_data.csv and, for double and times5, the main fits in ../admissible_aic/res.
# Writes res_MODE/{country}_K{K1}_{K2}_rep{fit}.pkl, in the layout of the main fits, and extra_MODE/ (parameters
# by name, inverse information, loss trace, run times). QUICK=1 gives a short test run in res_MODE_quick/.
import io
import os
import pickle
import sys
import time
from collections import OrderedDict
from pathlib import Path

import pandas
import torch

HERE = Path(__file__).resolve().parent
REAL = HERE.parent
for folder in (REAL.parent, REAL / "admissible_aic", REAL / "cv_5fold"):
    sys.path.insert(0, str(folder))
MAIN_RES = REAL / "admissible_aic" / "res"

from depend_funcs_ig_poly import (  # noqa: E402
    NonIgnorableImputerInfer_poly_reg,
    NonIgnorableImputerInfer_poly_reg_stand_alone,
    mean_analysis_model,
)
from _per_country_dims import COUNTRY_NAMES, country_dims  # noqa: E402
from _unpack import unpack_params  # noqa: E402

torch.set_default_tensor_type(torch.DoubleTensor)


class Reader(pickle.Unpickler):
    # reads a saved fit (a pickle of torch tensors)
    def find_class(self, module, name):
        if (module, name) == ("torch.storage", "_load_from_bytes"):
            return lambda data: torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return torch._utils._rebuild_tensor_v2
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        raise ValueError((module, name))


mode = sys.argv[1]
reps = int(sys.argv[2])
rep_idx = int(sys.argv[3])
SCALE = {"double": 2.0, "times5": 5.0}
assert mode in ("zero", "double", "times5") and 0 <= reps < 29 and 0 <= rep_idx < 5
quick = os.environ.get("QUICK", "0") == "1"
country = COUNTRY_NAMES[reps]
n_eta, n_xi = country_dims(reps)
suffix = "_quick" if quick else ""
dst = HERE / f"res_{mode}{suffix}" / f"{country}_K{n_eta}_{n_xi}_rep{rep_idx}.pkl"
ext = HERE / f"extra_{mode}{suffix}" / f"{country}_K{n_eta}_{n_xi}_rep{rep_idx}.pt"
dst.parent.mkdir(exist_ok=True)
ext.parent.mkdir(exist_ok=True)
assert quick or not dst.exists(), dst
print(f"mode={mode} country_idx={reps}  country={country}  rep_idx={rep_idx}  "
      f"(n_eta, n_xi)=({n_eta}, {n_xi}) quick={quick}", flush=True)
t0 = time.monotonic()

torch.manual_seed(reps + rep_idx)

# ---- load data ----
responses = pandas.read_csv(REAL / "response_xcov_data.csv", header=0)
responses_subset = responses[responses["cntry"] == reps].iloc[:, 1:]
responses_subset_ts = torch.tensor(responses_subset.values[:, :20], dtype=torch.double)

n_responses = responses_subset_ts.shape[0]
n_cont = 10
n_bin = 0
n_ord = 10
n_items = n_cont + n_bin + n_ord
Mj = 4

x_covs = torch.randn(n_responses, 1)
x_covs[:, 0] = 1
x_covs1 = torch.tensor(responses_subset.values[:, 20:-1], dtype=torch.double)
n_covs1 = x_covs1.shape[1]
print(f"loaded {country}: N={n_responses}, n_covs1={n_covs1}", flush=True)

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
kappa_main = None
if mode in SCALE:
    with (MAIN_RES / dst.name).open("rb") as fp:
        main = Reader(fp).load()
    torch.testing.assert_close(main[10], responses_subset_ts, equal_nan=True)
    p_main = unpack_params(main[9], n_eta, n_xi)
    kappa_main = p_main["W_kappa"].clone()
    for key in ("log_sigma", "W_alpha", "W_beta", "B", "W_gamma", "W_zeta", "W_coeff_eta", "W_coeff_xi"):
        assert initial_values[key].shape == p_main[key].shape, key
        initial_values[key] = p_main[key].clone().double()
    initial_values["W_kappa"] = SCALE[mode] * kappa_main.double()
    del main
kappa_fixed = initial_values["W_kappa"].clone()

model = NonIgnorableImputerInfer_poly_reg(
    responses_subset_ts.clone(), x_covs.clone(), x_covs1.clone(), initial_values
)
n_adam, n_sa, n_m = (60, 40, 60) if quick else (6000, 3000, 15000)
model.fit(optimizer_choice="Adam", max_iter=n_adam, lr=0.01, fix_kappa=True)
model.fit(optimizer_choice="MySA_Ruppert", max_iter=n_sa, lr=0.01, fix_kappa=True)
t_fit = time.monotonic() - t0
assert torch.equal(model.W_kappa.detach(), kappa_fixed), "kappa moved"

w_alpha_mask = torch.ones(n_items, 1).bool()
w_alpha_mask[-n_ord:, 0] = False
w_beta_mask = torch.ones(n_items, n_eta).tril().bool()
w_zeta_mask = torch.ones(n_items, n_xi).tril().bool()
blocks = [
    model.log_sigma.detach().clone(),
    model.W_alpha.detach()[w_alpha_mask].clone().flatten(),
    model.W_beta.detach()[w_beta_mask].clone().flatten(),
    model.B.detach().clone().flatten(),
    model.W_gamma.detach().clone().flatten(),
    model.W_zeta.detach()[w_zeta_mask].clone().flatten(),
    model.W_kappa.detach().clone().flatten(),
    model.W_coeff_eta.detach().clone().flatten(),
    model.W_coeff_xi.detach().clone().flatten(),
]
params_hat = torch.cat(blocks, dim=0)
k_start = sum(b.numel() for b in blocks[:6])
kappa_idx = torch.arange(k_start, k_start + blocks[6].numel())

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
) = model_infer.infer(mis_copies=20, M=n_m, thinning=1, thinning2=10)
I_obs_inv_full = I_obs_inv.clone()

# Model with kappa fixed: information of the free parameters only.
p = params_hat.numel()
free = torch.ones(p, dtype=torch.bool)
free[kappa_idx] = False
I_obs = I_obs_inv_full.inverse()
I_obs = (I_obs + I_obs.T) / 2
I_ff_inv = I_obs[free][:, free].inverse()
I_obs_inv = torch.zeros(p, p)
I_obs_inv[free.nonzero().squeeze(1)[:, None], free.nonzero().squeeze(1)[None, :]] = I_ff_inv
D_hat_i_all = S_i_obs @ I_obs_inv * n_responses
Lambda_hat = (D_hat_i_all.T @ D_hat_i_all) / n_responses
assert (D_hat_i_all[:, kappa_idx] == 0).all()

params_vars = Lambda_hat.diag() / n_responses
params_vars1 = I_obs_inv.diag()

beta_hat, beta_vars1 = mean_analysis_model(
    responses_all, S_ij_all1, S_i_obs, D_hat_i_all, Lambda_hat
)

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
torch.save(
    {
        "mode": mode, "country": country, "rep": rep_idx, "seed": reps + rep_idx,
        "n_eta": n_eta, "n_xi": n_xi, "n": n_responses,
        "params": {k: v for k, v in params_hat_all.items() if isinstance(v, torch.Tensor)},
        "kappa_idx": kappa_idx, "kappa_main": kappa_main,
        "I_obs_inv_unrestricted": I_obs_inv_full, "I_obs_inv_used": I_obs_inv,
        "losses": torch.tensor(model.losses),
        "seconds_fit": t_fit, "seconds_total": time.monotonic() - t0,
        "iterations": (n_adam, n_sa, n_m),
    },
    ext,
)
print(f"saved {dst}  fit {t_fit:.0f}s  total {time.monotonic() - t0:.0f}s", flush=True)
