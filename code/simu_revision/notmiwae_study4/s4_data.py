"""Study IV data: the generator of simu4_20/simu4_gen.py, so that replicate r here is the
same dataset as simu4_20/data4/data_r.pkl (seed 0 for the parameters, seed r for
replicate r, r = 1..100), and the exact population means of the ten variables."""
import torch

N_RESPONSES, N_CONT, N_BIN, N_ETA, N_COVS = 5000, 5, 5, 2, 1
N_ITEMS = N_CONT + N_BIN
SIGMA = 0.5
REF_COL = 0


def _params():
    torch.manual_seed(0)
    W_alpha = torch.randn(N_ITEMS, N_COVS)
    W_beta = (torch.rand(N_ITEMS, N_ETA) + 0.5).tril()
    gamma_0 = torch.randn(N_ITEMS) * 0.1 - 1.95
    gamma_1 = torch.randn(N_ITEMS).abs() * 0.1 + 0.3
    x_covs = torch.randn(N_RESPONSES, N_COVS)
    x_covs[:, 0] = 1
    return W_alpha, W_beta, gamma_0, gamma_1, x_covs


def _generate(x_covs, W_alpha, W_beta, gamma_0, gamma_1):
    n = x_covs.shape[0]
    eta = torch.randn(n, N_ETA)
    responses = x_covs @ W_alpha.T + eta @ W_beta.T
    responses[:, :N_CONT] += torch.randn(n, N_CONT) * SIGMA
    responses[:, N_CONT:] = torch.bernoulli(torch.sigmoid(responses[:, N_CONT:]))
    linear_pred = gamma_0.unsqueeze(0) + gamma_1.unsqueeze(0) * responses[:, REF_COL].unsqueeze(1)
    mask = torch.rand(n, N_ITEMS) < torch.sigmoid(linear_pred)
    responses_masked = torch.where(mask, torch.tensor(float("nan")), responses)
    return responses, responses_masked


def replicate(rep):
    """Return (complete data, data with NaN for missing) for replicate rep, float64."""
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        W_alpha, W_beta, gamma_0, gamma_1, x_covs = _params()
        torch.manual_seed(rep)
        full, masked = _generate(x_covs, W_alpha, W_beta, gamma_0, gamma_1)
        valid = (~masked.isnan()).sum(dim=1) > 0
        return full[valid], masked[valid]
    finally:
        torch.set_default_dtype(old)


def true_means():
    """Exact population means: alpha_j for continuous items; for binary items
    E[sigmoid(alpha_j + beta_j' eta)] by Gauss-Hermite quadrature."""
    import numpy as np
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        W_alpha, W_beta, *_ = _params()
        nodes, weights = np.polynomial.hermite_e.hermegauss(200)
        nodes, weights = torch.tensor(nodes), torch.tensor(weights / weights.sum())
        mu = W_alpha[:, 0].clone()
        sd = W_beta.pow(2).sum(1).sqrt()
        for j in range(N_CONT, N_ITEMS):
            mu[j] = (torch.sigmoid(W_alpha[j, 0] + sd[j] * nodes) * weights).sum()
        return mu
    finally:
        torch.set_default_dtype(old)
