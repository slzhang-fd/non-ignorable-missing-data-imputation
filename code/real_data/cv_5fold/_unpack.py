"""Shared helpers for the 5-fold CV scripts.

Provides:
  - unpack_params(flat, n_eta, n_xi, n_covs1)  -> dict ready to feed into
    NonIgnorableImputerInfer_poly_reg(_stand_alone).__init__
  - pack_params(model, n_eta, n_xi)  -> 1D tensor with the same layout as
    the saved `params_hat` in res_selection_aic_refined/*.pkl
  - fold_split(N, fold_idx, seed=42, k=5) -> (train_idx, test_idx)

Constants below match the application (10 continuous + 10 ordinal items,
ordinal cutpoints with Mj=4 free parameters, n_covs1=10 covariates).
"""
from __future__ import annotations

import numpy as np
import torch

N_CONT = 10
N_BIN  = 0
N_ORD  = 10
N_ITEMS = N_CONT + N_BIN + N_ORD          # 20
MJ      = 4
N_COVS1 = 10                              # background covariates for latent regressions


def unpack_params(flat: torch.Tensor, n_eta: int, n_xi: int,
                  n_covs1: int = N_COVS1) -> dict:
    """Unpack the flat parameter vector saved in res_selection_aic_refined/*.pkl.

    Mirrors recompute_loglik_IS.unpack_params (line 82-119) exactly.
    """
    w_alpha_mask = torch.ones(N_ITEMS, 1).bool()
    w_alpha_mask[-N_ORD:, 0] = False
    w_beta_mask  = torch.ones(N_ITEMS, n_eta).tril().bool()
    w_zeta_mask  = torch.ones(N_ITEMS, n_xi).tril().bool()

    sizes = [
        ("log_sigma",   N_CONT),
        ("W_alpha_vec", int(w_alpha_mask.sum())),
        ("W_beta_vec",  int(w_beta_mask.sum())),
        ("B",           N_ORD * MJ),
        ("W_gamma",     N_ITEMS),
        ("W_zeta_vec",  int(w_zeta_mask.sum())),
        ("W_kappa",     n_xi * n_eta),
        ("W_coeff_eta", n_eta * n_covs1),
        ("W_coeff_xi",  n_xi * n_covs1),
    ]
    offs = np.cumsum([0] + [s for _, s in sizes])
    parts = {name: flat[offs[i]: offs[i + 1]] for i, (name, _) in enumerate(sizes)}

    W_alpha = torch.zeros(N_ITEMS, 1);     W_alpha[w_alpha_mask] = parts["W_alpha_vec"]
    W_beta  = torch.zeros(N_ITEMS, n_eta); W_beta[w_beta_mask]   = parts["W_beta_vec"]
    W_zeta  = torch.zeros(N_ITEMS, n_xi);  W_zeta[w_zeta_mask]   = parts["W_zeta_vec"]

    return {
        "log_sigma":       parts["log_sigma"].clone(),
        "W_alpha":         W_alpha,
        "W_beta":          W_beta,
        "B":               parts["B"].reshape(N_ORD, MJ).clone(),
        "W_gamma":         parts["W_gamma"].reshape(N_ITEMS, 1).clone(),
        "W_zeta":          W_zeta,
        "W_kappa":         parts["W_kappa"].reshape(n_xi, n_eta).clone(),
        "W_coeff_eta":     parts["W_coeff_eta"].reshape(n_eta, n_covs1).clone(),
        "W_coeff_xi":      parts["W_coeff_xi"].reshape(n_xi, n_covs1).clone(),
        "continuous_cols": range(N_CONT),
        "binary_cols":     range(N_CONT, N_CONT + N_BIN),
        "ordinal_cols":    range(N_CONT + N_BIN, N_CONT + N_BIN + N_ORD),
    }


def pack_params(model, n_eta: int, n_xi: int) -> torch.Tensor:
    """Pack a fitted model's parameters back into the same 1D layout as
    the saved `params_hat`. Mirrors model_selection_aic_extra.py:144-157.
    """
    w_alpha_mask = torch.ones(N_ITEMS, 1).bool()
    w_alpha_mask[-N_ORD:, 0] = False
    w_beta_mask  = torch.ones(N_ITEMS, n_eta).tril().bool()
    w_zeta_mask  = torch.ones(N_ITEMS, n_xi).tril().bool()
    return torch.cat(
        [
            model.log_sigma.detach().clone(),
            model.W_alpha.detach()[w_alpha_mask].clone().flatten(),
            model.W_beta.detach()[w_beta_mask].clone().flatten(),
            model.B.detach().clone().flatten(),
            model.W_gamma.detach().clone().flatten(),
            model.W_zeta.detach()[w_zeta_mask].clone().flatten(),
            model.W_kappa.detach().clone().flatten(),
            model.W_coeff_eta.detach().clone().flatten(),
            model.W_coeff_xi.detach().clone().flatten(),
        ],
        dim=0,
    )


def fold_split(N: int, fold_idx: int, seed: int = 42, k: int = 5):
    """Deterministic 5-fold random split for a country with N observations.

    Returns (train_idx, test_idx) as 1D LongTensors. Last fold absorbs the
    remainder so all rows are covered exactly once across the 5 folds.
    """
    if not 0 <= fold_idx < k:
        raise ValueError(f"fold_idx must be in [0, {k}); got {fold_idx}")
    gen = torch.Generator(); gen.manual_seed(seed)
    perm = torch.randperm(N, generator=gen)
    fold_size = N // k
    start = fold_idx * fold_size
    end   = N if fold_idx == k - 1 else (fold_idx + 1) * fold_size
    test_idx  = perm[start:end]
    train_idx = torch.cat([perm[:start], perm[end:]])
    return train_idx, test_idx


# Country and config tables (first 6 large-N countries, all 12 configs)
COUNTRY_CODE = [17, 0, 5, 6, 15, 12]
COUNTRY_NAME = ["IT", "AT", "CZ", "DE", "IE", "GB"]
N_ETA_ALL    = [1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7]
N_XI_ALL     = [1, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1]
N_CONFIGS    = len(N_ETA_ALL)              # 12
N_FOLDS      = 5
LABELS       = [f"({a},{b})" for a, b in zip(N_ETA_ALL, N_XI_ALL)]
