"""Data generators for revision simulations."""
from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch.distributions import MultivariateNormal

from common.sim_params import DIRECT_COV_DIMS, STUDY2_DIMS, make_direct_covariate_params, make_study2_params


def generate_nonignorable_mixed_data(
    x_covs: torch.Tensor,
    measurement_sigma: torch.Tensor | float,
    W_alpha: torch.Tensor,
    W_beta: torch.Tensor,
    W_gamma: torch.Tensor,
    W_zeta: torch.Tensor,
    W_kappa: torch.Tensor,
    n_cont: int,
    n_bin: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate complete and masked mixed data under the paper's MNAR factor DGP."""
    n_responses, _ = x_covs.shape
    n_items, n_eta = W_beta.shape
    _, n_xi = W_zeta.shape
    continuous_cols = torch.arange(n_cont)
    binary_cols = torch.arange(n_cont, n_cont + n_bin)

    eta = MultivariateNormal(
        torch.zeros(n_eta, dtype=x_covs.dtype),
        torch.eye(n_eta, dtype=x_covs.dtype),
    ).sample((n_responses,))
    xi = eta @ W_kappa.T + MultivariateNormal(
        torch.zeros(n_xi, dtype=x_covs.dtype),
        torch.eye(n_xi, dtype=x_covs.dtype),
    ).sample((n_responses,))

    responses = x_covs @ W_alpha.T + eta @ W_beta.T
    responses[:, continuous_cols] += torch.randn(n_responses, n_cont, dtype=x_covs.dtype) * measurement_sigma
    responses[:, binary_cols] = torch.bernoulli(torch.sigmoid(responses[:, binary_cols]))

    missing_lp = x_covs @ W_gamma.T + xi @ W_zeta.T
    mask = torch.rand(n_responses, n_items, dtype=x_covs.dtype) < torch.sigmoid(missing_lp)
    responses_masked = torch.where(mask, torch.tensor(float("nan"), dtype=x_covs.dtype), responses)
    return responses, responses_masked


def make_study2_x(n: int, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    x_covs = torch.ones(n, STUDY2_DIMS.n_covs, dtype=dtype)
    return x_covs


def generate_study2_rep(rep: int, dtype: torch.dtype = torch.float64) -> Dict[str, torch.Tensor]:
    """Generate one Study II replication and keep the complete truth."""
    dims = STUDY2_DIMS
    params = make_study2_params(dtype=dtype)
    x_covs = make_study2_x(dims.n_responses, dtype=dtype)

    torch.manual_seed(rep)
    responses, responses_masked = generate_nonignorable_mixed_data(
        x_covs,
        params["measurement_sigma"],
        params["W_alpha"],
        params["W_beta"],
        params["W_gamma"],
        params["W_zeta"],
        params["W_kappa"],
        dims.n_cont,
        dims.n_bin,
    )

    valid_rows = (~responses_masked.isnan()).sum(dim=1) > 0
    responses = responses[valid_rows].clone()
    responses_masked = responses_masked[valid_rows].clone()
    x_covs = x_covs[valid_rows].clone()

    return {
        "rep": rep,
        "responses": responses,
        "responses_masked": responses_masked,
        "x_covs": x_covs,
        "true_mean_sample": responses.mean(0),
        "missing_rate": responses_masked.isnan().double().mean(),
        "params": params,
        "dims": dims,
    }


def make_direct_covariate_x(n: int, rep: int, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    torch.manual_seed(10_000 + rep)
    x_covs = torch.ones(n, DIRECT_COV_DIMS.n_covs, dtype=dtype)
    x_covs[:, 1] = torch.randn(n, dtype=dtype)
    return x_covs


def generate_direct_covariate_rep(
    rep: int,
    direct_strength: float,
    dtype: torch.dtype = torch.float64,
) -> Dict[str, torch.Tensor]:
    """Generate one replication for the direct-covariate-effect sensitivity study."""
    dims = DIRECT_COV_DIMS
    params = make_direct_covariate_params(direct_strength, dtype=dtype)
    x_covs = make_direct_covariate_x(dims.n_responses, rep=rep, dtype=dtype)

    torch.manual_seed(rep)
    responses, responses_masked = generate_nonignorable_mixed_data(
        x_covs,
        params["measurement_sigma"],
        params["W_alpha"],
        params["W_beta"],
        params["W_gamma"],
        params["W_zeta"],
        params["W_kappa"],
        dims.n_cont,
        dims.n_bin,
    )

    valid_rows = (~responses_masked.isnan()).sum(dim=1) > 0
    responses = responses[valid_rows].clone()
    responses_masked = responses_masked[valid_rows].clone()
    x_covs = x_covs[valid_rows].clone()

    return {
        "rep": rep,
        "direct_strength": direct_strength,
        "responses": responses,
        "responses_masked": responses_masked,
        "x_covs": x_covs,
        "true_mean_sample": responses.mean(0),
        "missing_rate": responses_masked.isnan().double().mean(),
        "params": params,
        "dims": dims,
    }


def estimate_population_truth_study2(
    n_truth: int = 200_000,
    seed: int = 12345,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Monte Carlo population mean for Study II."""
    dims = STUDY2_DIMS
    params = make_study2_params(dtype=dtype)
    x_covs = make_study2_x(n_truth, dtype=dtype)
    torch.manual_seed(seed)
    responses, _ = generate_nonignorable_mixed_data(
        x_covs,
        params["measurement_sigma"],
        params["W_alpha"],
        params["W_beta"],
        params["W_gamma"],
        params["W_zeta"],
        params["W_kappa"],
        dims.n_cont,
        dims.n_bin,
    )
    return responses.mean(0)


def estimate_population_truth_direct_covariate(
    direct_strength: float,
    n_truth: int = 200_000,
    seed: int = 12345,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Monte Carlo population mean for the direct-effect DGP."""
    dims = DIRECT_COV_DIMS
    params = make_direct_covariate_params(direct_strength, dtype=dtype)
    x_covs = make_direct_covariate_x(n_truth, rep=seed, dtype=dtype)
    torch.manual_seed(seed)
    responses, _ = generate_nonignorable_mixed_data(
        x_covs,
        params["measurement_sigma"],
        params["W_alpha"],
        params["W_beta"],
        params["W_gamma"],
        params["W_zeta"],
        params["W_kappa"],
        dims.n_cont,
        dims.n_bin,
    )
    return responses.mean(0)
