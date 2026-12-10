"""Posterior-IS marginal log-likelihood for held-out evaluation.

This is a verbatim copy of ``marginal_loglik_posterior_IS`` from
``real_data/recompute_loglik_IS.py`` (lines 123-242), factored out so the
5-fold CV worker can import it without executing that file's top-level
SLURM/loading code.

Operates on either ``NonIgnorableImputerInfer_poly_reg`` or its
``_stand_alone`` counterpart from depend_funcs_ig_poly.py: needs only the
attributes ``responses, missing_indices, x_covs, x_covs1, z_variables,
n_responses, n_eta, n_xi, continuous_cols, binary_cols, ordinal_cols,
W_alpha, W_beta, log_sigma, B, W_gamma, W_zeta, W_kappa, W_coeff_eta,
W_coeff_xi`` and the Gibbs samplers ``sample_eta, sample_xi, impute``.
"""
import sys

import numpy as np
import torch
from torch.distributions import Normal

sys.path.append("../..")
sys.path.append("..")
from depend_funcs_ig_poly import trans_B_to_D  # noqa: E402


def marginal_loglik_posterior_IS(model, M_burn, M_gibbs, M_is, c_inflate, seed):
    torch.manual_seed(seed)
    N  = model.n_responses
    K1 = model.n_eta
    K2 = model.n_xi
    K  = K1 + K2

    # ---- Phase 1: Gibbs burn-in + sample collection ----
    for _ in range(M_burn):
        with torch.no_grad():
            model.sample_eta()
            model.sample_xi()
            model.impute()

    eta_samples = torch.zeros(M_gibbs, N, K1)
    xi_samples  = torch.zeros(M_gibbs, N, K2)
    for t in range(M_gibbs):
        with torch.no_grad():
            model.sample_eta()
            model.sample_xi()
            model.impute()
            eta_samples[t] = model.eta.clone()
            xi_samples[t]  = model.xi.clone()

    # ---- Phase 2: per-unit Gaussian proposal from posterior moments ----
    zeta = torch.cat([eta_samples, xi_samples], dim=-1)
    mu_post = zeta.mean(dim=0)
    centered = zeta - mu_post.unsqueeze(0)
    Sigma_post = torch.einsum("mnk,mnl->nkl", centered, centered) / max(M_gibbs - 1, 1)
    Sigma_prop = c_inflate * Sigma_post + 1e-6 * torch.eye(K).expand(N, K, K)
    L = torch.linalg.cholesky(Sigma_prop)
    log_det_Sigma_prop = 2.0 * torch.log(L.diagonal(dim1=-2, dim2=-1)).sum(dim=-1)
    del zeta, centered, Sigma_post, eta_samples, xi_samples

    # ---- Phase 3: IS evaluation ----
    obs_mask    = ~model.missing_indices
    responses   = model.responses
    x_covs      = model.x_covs
    x_covs1     = model.x_covs1
    z_variables = model.z_variables

    W_alpha     = model.W_alpha.detach()
    W_beta      = model.W_beta.detach().tril()
    sigma       = model.log_sigma.detach().exp()
    B           = model.B.detach()
    W_gamma     = model.W_gamma.detach()
    W_zeta      = model.W_zeta.detach().tril()
    W_kappa     = model.W_kappa.detach()
    W_coeff_eta = model.W_coeff_eta.detach()
    W_coeff_xi  = model.W_coeff_xi.detach()

    cont = list(model.continuous_cols)
    binc = list(model.binary_cols)
    ordc = list(model.ordinal_cols)

    eta_prior_mean  = x_covs1 @ W_coeff_eta.T
    xi_prior_mean_x = x_covs1 @ W_coeff_xi.T
    D_temp = trans_B_to_D(B) if ordc else None
    log_two_pi = float(np.log(2 * np.pi))

    log_w = torch.zeros(M_is, N)
    for m in range(M_is):
        eps = torch.randn(N, K)
        sample = mu_post + torch.einsum("nij,nj->ni", L, eps)
        eta_m = sample[:, :K1]
        xi_m  = sample[:, K1:]

        ll = torch.zeros(N)
        if cont:
            tc = x_covs @ W_alpha[cont, :].T + eta_m @ W_beta[cont, :].T
            for ij, j in enumerate(cont):
                lj = Normal(tc[:, ij], sigma[ij]).log_prob(responses[:, j])
                ll = ll + torch.where(obs_mask[:, j], lj, torch.zeros_like(lj))
        if binc:
            tb = x_covs @ W_alpha[binc, :].T + eta_m @ W_beta[binc, :].T
            for ij, j in enumerate(binc):
                lj = responses[:, j] * tb[:, ij] - torch.log1p(torch.exp(tb[:, ij]))
                ll = ll + torch.where(obs_mask[:, j], lj, torch.zeros_like(lj))
        if ordc:
            to_ = x_covs[:, 1:] @ W_alpha[ordc, 1:].T + eta_m @ W_beta[ordc, :].T
            for ij, j in enumerate(ordc):
                yj = responses[:, j].int()
                lj = torch.log(
                    torch.sigmoid(to_[:, ij] - D_temp[ij, yj])
                    - torch.sigmoid(to_[:, ij] - D_temp[ij, yj + 1])
                )
                ll = ll + torch.where(obs_mask[:, j], lj, torch.zeros_like(lj))
        tz = x_covs @ W_gamma.T + xi_m @ W_zeta.T
        ll = ll + (z_variables * tz - torch.log1p(torch.exp(tz))).sum(dim=1)

        log_prior_eta = Normal(eta_prior_mean, 1.0).log_prob(eta_m).sum(dim=-1)
        log_prior_xi  = Normal(
            xi_prior_mean_x + eta_m @ W_kappa.T, 1.0
        ).log_prob(xi_m).sum(dim=-1)
        log_prior = log_prior_eta + log_prior_xi

        quad = (eps ** 2).sum(dim=-1)
        log_q = -0.5 * K * log_two_pi - 0.5 * log_det_Sigma_prop - 0.5 * quad

        log_w[m, :] = ll + log_prior - log_q

    log_marginal_per_unit = torch.logsumexp(log_w, dim=0) - float(np.log(M_is))
    log_w_centered = log_w - log_w.max(dim=0, keepdim=True).values
    w = log_w_centered.exp()
    ess = (w.sum(dim=0).pow(2)) / (w.pow(2).sum(dim=0))
    return (log_marginal_per_unit.sum().item(),
            float(ess.median()), float(ess.quantile(0.10)), float(ess.min()))
