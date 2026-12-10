"""Direct-covariate simulation: restricted latent-only covariate model."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import torch

THIS_DIR = Path(__file__).resolve().parent
REVISION_DIR = THIS_DIR.parent
PROJECT_ROOT = Path(os.getenv("PROJECT_ROOT", THIS_DIR.parents[1]))
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(REVISION_DIR))
sys.path.insert(0, str(PROJECT_ROOT))

from common.run_utils import get_rep, load_pickle, save_pickle  # noqa: E402
from common.sim_params import DIRECT_COV_DIMS  # noqa: E402
from depend_funcs_ignorable import mean_analysis_model  # noqa: E402
from depend_funcs_covariate import (  # noqa: E402
    NonIgnorableLatentCovInfer,
    NonIgnorableLatentCovInferStandAlone,
)


def _strength_label(delta: float) -> str:
    return f"delta_{delta:.3f}".replace(".", "p").replace("-", "m")


def main() -> None:
    torch.set_default_dtype(torch.float64)
    rep = get_rep(default=1)
    torch.manual_seed(rep)  # the fit of replicate r uses seed r
    direct_strength = float(os.getenv("DIRECT_STRENGTH", "0.3"))
    label = _strength_label(direct_strength)
    data_root = Path(os.getenv("DATA_ROOT", THIS_DIR / "data_cov"))
    out_root = Path(os.getenv("RES_ROOT", THIS_DIR / "res_cov"))
    out_dir = out_root / label / "restricted"

    data = load_pickle(data_root / label / f"data_{rep}.pkl")
    responses_masked = data["responses_masked"].clone()
    x_covs = data["x_covs"].clone()
    n_responses = responses_masked.shape[0]
    dims = DIRECT_COV_DIMS
    n_nonint_covs = dims.n_covs - 1

    w_beta_mask = torch.ones(dims.n_items, dims.n_eta).tril().bool()
    w_zeta_mask = torch.ones(dims.n_items, dims.n_xi).tril().bool()
    w_kappa_mask = torch.ones(dims.n_xi, dims.n_eta).bool()
    print(
        f"rep={rep}; direct_strength={direct_strength}; restricted latent-only model; "
        f"missing_rate={responses_masked.isnan().double().mean().item():.4f}"
    )

    result = {
        "method": "restricted_latent_covariate_only",
        "rep": rep,
        "direct_strength": direct_strength,
        "true_mean_sample": data["true_mean_sample"],
        "true_mean_population": data.get("true_mean_population"),
        "missing_rate": data["missing_rate"],
    }
    start_time = time.time()
    try:
        initial_values = {
            "log_sigma": torch.zeros(dims.n_cont),
            "alpha0": torch.zeros(dims.n_items, 1),
            "B_eta": torch.zeros(dims.n_eta, n_nonint_covs),
            "W_beta": torch.zeros(dims.n_items, dims.n_eta).tril(),
            "W_gamma": torch.zeros(dims.n_items, dims.n_covs) - 3.0,
            "W_zeta": torch.zeros(dims.n_items, dims.n_xi).tril(),
            "W_kappa": torch.zeros(dims.n_xi, dims.n_eta),
        }
        model = NonIgnorableLatentCovInfer(
            responses_masked.clone(), dims.n_eta, dims.n_xi, x_covs.clone(), initial_values
        )
        model.fit(optimizer_choice="Adam", max_iter=int(os.getenv("FIT_ADAM", "3000")), lr=float(os.getenv("LR", "0.01")))
        model.fit(optimizer_choice="MySA_Ruppert", max_iter=int(os.getenv("FIT_SA", "3000")), lr=float(os.getenv("LR", "0.01")))

        params_hat = torch.cat(
            [
                model.log_sigma.detach().clone(),
                model.alpha0.detach().clone().flatten(),
                model.B_eta.detach().clone().flatten(),
                model.W_beta.detach()[w_beta_mask].clone().flatten(),
                model.W_gamma.detach().clone().flatten(),
                model.W_zeta.detach()[w_zeta_mask].clone().flatten(),
                model.W_kappa.detach()[w_kappa_mask].clone().flatten(),
            ],
            dim=0,
        )
        params_hat_all = {
            "log_sigma": model.log_sigma.detach().clone(),
            "alpha0": model.alpha0.detach().clone(),
            "B_eta": model.B_eta.detach().clone(),
            "W_beta": model.W_beta.detach().clone(),
            "W_gamma": model.W_gamma.detach().clone(),
            "W_zeta": model.W_zeta.detach().clone(),
            "W_kappa": model.W_kappa.detach().clone(),
            "w_kappa_mask": w_kappa_mask.clone(),
        }
        model_infer = NonIgnorableLatentCovInferStandAlone(
            responses_masked.clone(), dims.n_eta, dims.n_xi, x_covs.clone(), params_hat_all
        )
        responses_all, S_ij_all1, S_i_obs, D_hat_i_all, Lambda_hat, I_obs_inv = model_infer.infer(
            mis_copies=int(os.getenv("MIS_COPIES", "20")),
            M=int(os.getenv("INFER_M", "2000")),
            thinning=int(os.getenv("THINNING", "1")),
            thinning2=int(os.getenv("THINNING2", "10")),
        )
        beta_hat, beta_vars = mean_analysis_model(
            responses_all, S_ij_all1, S_i_obs, D_hat_i_all, Lambda_hat
        )
        result.update(
            {
                "failed": False,
                "beta_hat": beta_hat.detach().clone(),
                "beta_vars": beta_vars.detach().clone(),
                "params_hat": params_hat.detach().clone(),
                "params_vars": (Lambda_hat.diag() / n_responses).detach().clone(),
                "params_vars_iobs": I_obs_inv.diag().detach().clone(),
                "alpha0_hat": model.alpha0.detach().clone(),
                "B_eta_hat": model.B_eta.detach().clone(),
                "W_alpha_restricted_hat": model.response_W_alpha().detach().clone(),
            }
        )
    except Exception as exc:
        result.update({"failed": True, "error": repr(exc)})
        raise
    finally:
        result["runtime"] = time.time() - start_time
        save_pickle(result, out_dir / f"res_{rep}.pkl")
        print(f"saved {out_dir / f'res_{rep}.pkl'}; runtime={result['runtime']:.2f}s")


if __name__ == "__main__":
    main()
