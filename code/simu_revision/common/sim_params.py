"""Shared parameter settings for the revision simulations.

The Study II settings mirror simu2_1.py/simu2_2.py: N=5000, 10
continuous variables, 10 binary variables, K_eta=4, K_xi=1, intercept-only
covariates, non-ignorable missingness generated through xi.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch


@dataclass(frozen=True)
class SimDims:
    n_responses: int
    n_cont: int
    n_bin: int
    n_eta: int
    n_xi: int
    n_covs: int

    @property
    def n_items(self) -> int:
        return self.n_cont + self.n_bin


STUDY2_DIMS = SimDims(
    n_responses=5000,
    n_cont=10,
    n_bin=10,
    n_eta=4,
    n_xi=1,
    n_covs=1,
)

DIRECT_COV_DIMS = SimDims(
    n_responses=5000,
    n_cont=10,
    n_bin=10,
    n_eta=4,
    n_xi=1,
    n_covs=2,  # intercept + one substantive covariate
)


def make_study2_params(dtype: torch.dtype = torch.float64) -> Dict[str, torch.Tensor]:
    """Fixed Study II parameters, matching the original simu2 scripts."""
    torch.manual_seed(0)
    dims = STUDY2_DIMS
    n_items = dims.n_items

    params = {
        "measurement_sigma": torch.tensor(0.5, dtype=dtype),
        "W_alpha": torch.randn(n_items, dims.n_covs, dtype=dtype),
        "W_beta": (torch.rand(n_items, dims.n_eta, dtype=dtype) + 0.5).tril(),
        "W_gamma": torch.randn(n_items, dims.n_covs, dtype=dtype) * 0.5 - 3.0,
        "W_zeta": (torch.rand(n_items, dims.n_xi, dtype=dtype) + 0.2).tril(),
        "W_kappa": torch.rand(dims.n_xi, dims.n_eta, dtype=dtype) + 1.0,
    }
    return params


def make_direct_covariate_params(
    direct_strength: float,
    dtype: torch.dtype = torch.float64,
) -> Dict[str, torch.Tensor]:
    """Parameters for the direct-covariate-effect sensitivity simulation.

    The generated response equation is algebraically

        y = alpha0 + (Lambda B_eta + D_direct) x + eta_resid Lambda' + noise,

    where D_direct is the omitted direct covariate effect in the restricted fit.
    The full fit estimates an unrestricted W_alpha; the restricted fit estimates
    alpha0 and B_eta and enforces W_alpha[:, 1:] = W_beta @ B_eta.
    """
    torch.manual_seed(0)
    dims = DIRECT_COV_DIMS
    n_items = dims.n_items
    n_nonint_covs = dims.n_covs - 1

    measurement_sigma = torch.tensor(0.5, dtype=dtype)
    alpha0 = torch.randn(n_items, 1, dtype=dtype)
    W_beta = (torch.rand(n_items, dims.n_eta, dtype=dtype) + 0.5).tril()

    # Latent-mediated covariate effects.  Nonzero values are deliberately modest
    # so the induced marginal shifts are not too extreme for binary variables.
    B_eta = torch.zeros(dims.n_eta, n_nonint_covs, dtype=dtype)
    base = torch.linspace(-0.30, 0.30, dims.n_eta, dtype=dtype).unsqueeze(1)
    B_eta[:, :] = base[:, :n_nonint_covs]

    # Sparse, alternating-sign direct effects across items.  This avoids making
    # all item means move in the same direction and gives a meaningful stress test.
    signs = torch.ones(n_items, n_nonint_covs, dtype=dtype)
    signs[1::2, :] = -1.0
    sparsity = torch.zeros(n_items, n_nonint_covs, dtype=dtype)
    sparsity[::2, :] = 1.0
    sparsity[1::5, :] = 1.0
    D_direct = direct_strength * signs * sparsity

    W_alpha = torch.cat([alpha0, W_beta @ B_eta + D_direct], dim=1)

    W_gamma = torch.zeros(n_items, dims.n_covs, dtype=dtype)
    W_gamma[:, 0] = torch.randn(n_items, dtype=dtype) * 0.5 - 3.0
    # Keep the missingness covariate effect at zero so this simulation isolates
    # misspecification of the response-side direct effect.
    W_gamma[:, 1:] = 0.0
    W_zeta = (torch.rand(n_items, dims.n_xi, dtype=dtype) + 0.2).tril()
    W_kappa = torch.rand(dims.n_xi, dims.n_eta, dtype=dtype) + 1.0

    return {
        "measurement_sigma": measurement_sigma,
        "alpha0": alpha0,
        "B_eta": B_eta,
        "D_direct": D_direct,
        "W_alpha": W_alpha,
        "W_beta": W_beta,
        "W_gamma": W_gamma,
        "W_zeta": W_zeta,
        "W_kappa": W_kappa,
    }
