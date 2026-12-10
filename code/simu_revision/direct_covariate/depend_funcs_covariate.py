"""Restricted non-ignorable model for the direct-covariate-effect simulation.

This module adds a response-side rank/latent constraint:

    W_alpha = [alpha0, W_beta @ B_eta]

for the non-intercept covariates.  The model therefore allows covariates to shift
manifest variables only through the latent response factors.  The full comparator
is the existing NonIgnorableImputerInfer class, which estimates an unrestricted
W_alpha.
"""
from __future__ import annotations

import torch
from pg_sampler import random_polyagamma  # Pólya-Gamma draws from a seeded generator
from torch.distributions import MultivariateNormal, Normal
from torch.func import jacfwd
from torch.nn import Parameter

from depend_funcs import MySA_Ruppert1
from depend_funcs_nonignorable import sample_eta_mixed_nonig_jit, sample_xi_combined_jit


class NonIgnorableLatentCovInfer:
    """Non-ignorable imputer with latent-only response covariate effects."""

    def __init__(self, responses, n_eta, n_xi, x_covs, initial_values):
        self.missing_indices = torch.isnan(responses)
        self.z_variables = self.missing_indices.double()
        self.n_responses, self.n_items = responses.shape
        self.n_eta = n_eta
        self.n_xi = n_xi
        self.n_fixed_effects = x_covs.shape[1]
        self.n_nonint_covs = max(self.n_fixed_effects - 1, 0)
        self.continuous_cols = []
        self.binary_cols = []

        for col in range(self.n_items):
            observed = responses[~torch.isnan(responses[:, col]), col]
            unique_values = torch.unique(observed)
            if len(unique_values) == 2 and (0 in unique_values) and (1 in unique_values):
                self.binary_cols.append(col)
                prob = observed.mean().clamp(0.001, 0.999)
                responses[torch.isnan(responses[:, col]), col] = torch.bernoulli(
                    prob * torch.ones((torch.isnan(responses[:, col]).sum(),), dtype=responses.dtype)
                )
            else:
                self.continuous_cols.append(col)
                mean_val = observed.mean() if observed.numel() > 0 else torch.tensor(0.0, dtype=responses.dtype)
                std_val = observed.std() if observed.numel() > 1 else torch.tensor(1.0, dtype=responses.dtype)
                if not torch.isfinite(std_val) or std_val <= 0:
                    std_val = torch.tensor(1.0, dtype=responses.dtype)
                responses[torch.isnan(responses[:, col]), col] = torch.normal(
                    mean=mean_val,
                    std=std_val,
                    size=(torch.isnan(responses[:, col]).sum(),),
                )
        self.responses = responses
        self.n_cont = len(self.continuous_cols)
        self.n_bin = len(self.binary_cols)
        self.x_covs = x_covs

        self.alpha0 = Parameter(initial_values["alpha0"])
        self.B_eta = Parameter(initial_values["B_eta"])
        self.W_beta = Parameter(initial_values["W_beta"])
        self.W_gamma = Parameter(initial_values["W_gamma"])
        self.W_zeta = Parameter(initial_values["W_zeta"])
        self.W_kappa = Parameter(initial_values["W_kappa"])
        self.log_sigma = Parameter(initial_values["log_sigma"])

        self.eta = torch.randn(self.n_responses, self.n_eta, dtype=responses.dtype)
        self.xi = torch.randn(self.n_responses, self.n_xi, dtype=responses.dtype)
        self.losses = []

    def response_W_alpha(self, W_beta=None, alpha0=None, B_eta=None):
        W_beta = self.W_beta if W_beta is None else W_beta
        alpha0 = self.alpha0 if alpha0 is None else alpha0
        B_eta = self.B_eta if B_eta is None else B_eta
        W_beta_tri = W_beta.tril()
        if self.n_nonint_covs == 0:
            return alpha0
        return torch.cat([alpha0, W_beta_tri @ B_eta], dim=1)

    def sample_eta(self):
        W_beta_tri = self.W_beta.tril()
        W_alpha = self.response_W_alpha(W_beta=W_beta_tri)
        temp = self.x_covs @ W_alpha[self.binary_cols, :].T + self.eta @ W_beta_tri[self.binary_cols, :].T
        Omega = torch.tensor(
            random_polyagamma(torch.ones(temp.shape), temp),
            dtype=torch.get_default_dtype(),
        )
        StandNormals = torch.randn(self.n_responses, self.n_eta, dtype=self.responses.dtype)
        self.eta = sample_eta_mixed_nonig_jit(
            self.responses[:, self.continuous_cols],
            self.responses[:, self.binary_cols],
            W_beta_tri[self.continuous_cols, :],
            W_beta_tri[self.binary_cols, :],
            self.x_covs @ W_alpha[self.continuous_cols, :].T,
            self.x_covs @ W_alpha[self.binary_cols, :].T,
            self.log_sigma.exp().pow(-2),
            self.W_kappa,
            self.xi,
            Omega,
            StandNormals,
        )

    def sample_xi(self):
        W_zeta_tri = self.W_zeta.tril()
        temp = self.x_covs @ self.W_gamma.T + self.xi @ W_zeta_tri.T
        Omega = torch.tensor(
            random_polyagamma(torch.ones(temp.shape), temp),
            dtype=torch.get_default_dtype(),
        )
        StandNormals = torch.randn(self.n_responses, self.n_xi, dtype=self.responses.dtype)
        self.xi = sample_xi_combined_jit(
            self.z_variables,
            W_zeta_tri,
            self.x_covs @ self.W_gamma.T,
            self.eta @ self.W_kappa.T,
            Omega,
            StandNormals,
        )

    def impute(self):
        W_beta_tri = self.W_beta.tril()
        W_alpha = self.response_W_alpha(W_beta=W_beta_tri)
        response_temp = self.x_covs @ W_alpha.T + self.eta @ W_beta_tri.T
        response_temp[:, self.continuous_cols] += torch.randn(self.n_responses, self.n_cont, dtype=self.responses.dtype) * self.log_sigma.exp()
        response_temp[:, self.binary_cols] = torch.bernoulli(torch.sigmoid(response_temp[:, self.binary_cols]))
        self.responses[self.missing_indices] = response_temp[self.missing_indices]

    def calcu_loglik(self):
        W_beta_tri = self.W_beta.tril()
        W_zeta_tri = self.W_zeta.tril()
        W_alpha = self.response_W_alpha(W_beta=W_beta_tri)
        temp = self.x_covs @ W_alpha.T + self.eta @ W_beta_tri.T
        loglik = MultivariateNormal(
            torch.zeros(self.n_cont, dtype=self.responses.dtype),
            covariance_matrix=torch.diag(self.log_sigma.exp().pow(2)),
        ).log_prob(self.responses[:, self.continuous_cols] - temp[:, self.continuous_cols]).sum()
        loglik += (
            self.responses[:, self.binary_cols] * temp[:, self.binary_cols]
            - torch.log1p(torch.exp(temp[:, self.binary_cols]))
        ).sum()
        temp_z = self.x_covs @ self.W_gamma.T + self.xi @ W_zeta_tri.T
        loglik += (self.z_variables * temp_z - torch.log1p(torch.exp(temp_z))).sum()
        loglik += Normal(0, 1).log_prob(self.xi - self.eta @ self.W_kappa.T).sum()
        loglik += Normal(0, 1).log_prob(self.eta).sum()
        return loglik / self.n_responses

    def fit(self, optimizer_choice="SGD", max_iter=200, lr=0.1, alpha=0.51):
        params = [
            self.log_sigma,
            self.alpha0,
            self.B_eta,
            self.W_beta,
            self.W_gamma,
            self.W_zeta,
            self.W_kappa,
        ]
        if optimizer_choice == "SGD":
            optimizer = torch.optim.SGD(params, lr=lr)
        elif optimizer_choice == "Adam":
            optimizer = torch.optim.Adam(params, lr=lr)
        elif optimizer_choice == "MySA_Ruppert":
            optimizer = MySA_Ruppert1(params, lr=lr, alpha=alpha, burn_in=1000)
        else:
            raise ValueError("optimizer_choice must be SGD, Adam, or MySA_Ruppert")

        for i in range(max_iter):
            with torch.no_grad():
                self.sample_eta()
                self.sample_xi()
                self.impute()
            loss = -self.calcu_loglik()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            self.losses.append(loss.item())
            if (i + 1) % 10 == 0:
                print(f"Epoch {i + 1}/{max_iter}, Loss: {loss.item()}")


class NonIgnorableLatentCovInferStandAlone:
    """Stand-alone inference for NonIgnorableLatentCovInfer."""

    def __init__(self, responses, n_eta, n_xi, x_covs, params_hat_all):
        self.missing_indices = torch.isnan(responses)
        self.z_variables = self.missing_indices.double()
        self.n_responses, self.n_items = responses.shape
        self.n_eta = n_eta
        self.n_xi = n_xi
        self.n_fixed_effects = x_covs.shape[1]
        self.n_nonint_covs = max(self.n_fixed_effects - 1, 0)
        self.continuous_cols = []
        self.binary_cols = []

        for col in range(self.n_items):
            observed = responses[~torch.isnan(responses[:, col]), col]
            unique_values = torch.unique(observed)
            if len(unique_values) == 2 and (0 in unique_values) and (1 in unique_values):
                self.binary_cols.append(col)
                prob = observed.mean().clamp(0.001, 0.999)
                responses[torch.isnan(responses[:, col]), col] = torch.bernoulli(
                    prob * torch.ones((torch.isnan(responses[:, col]).sum(),), dtype=responses.dtype)
                )
            else:
                self.continuous_cols.append(col)
                mean_val = observed.mean() if observed.numel() > 0 else torch.tensor(0.0, dtype=responses.dtype)
                std_val = observed.std() if observed.numel() > 1 else torch.tensor(1.0, dtype=responses.dtype)
                if not torch.isfinite(std_val) or std_val <= 0:
                    std_val = torch.tensor(1.0, dtype=responses.dtype)
                responses[torch.isnan(responses[:, col]), col] = torch.normal(
                    mean=mean_val,
                    std=std_val,
                    size=(torch.isnan(responses[:, col]).sum(),),
                )
        self.responses = responses
        self.n_cont = len(self.continuous_cols)
        self.n_bin = len(self.binary_cols)
        self.x_covs = x_covs

        self.log_sigma = params_hat_all["log_sigma"]
        self.alpha0 = params_hat_all["alpha0"]
        self.B_eta = params_hat_all["B_eta"]
        self.W_beta = params_hat_all["W_beta"]
        self.w_beta_mask = torch.ones(self.W_beta.shape).tril().bool()
        self.W_gamma = params_hat_all["W_gamma"]
        self.W_zeta = params_hat_all["W_zeta"]
        self.w_zeta_mask = torch.ones(self.W_zeta.shape).tril().bool()
        self.W_kappa = params_hat_all["W_kappa"]
        self.w_kappa_mask = params_hat_all["w_kappa_mask"]

        self.eta = torch.randn(self.n_responses, self.n_eta, dtype=responses.dtype)
        self.xi = torch.randn(self.n_responses, self.n_xi, dtype=responses.dtype)

    def response_W_alpha(self, W_beta=None, alpha0=None, B_eta=None):
        W_beta = self.W_beta if W_beta is None else W_beta
        alpha0 = self.alpha0 if alpha0 is None else alpha0
        B_eta = self.B_eta if B_eta is None else B_eta
        W_beta_tri = W_beta.tril()
        if self.n_nonint_covs == 0:
            return alpha0
        return torch.cat([alpha0, W_beta_tri @ B_eta], dim=1)

    def sample_eta(self):
        W_beta_tri = self.W_beta.tril()
        W_alpha = self.response_W_alpha(W_beta=W_beta_tri)
        temp = self.x_covs @ W_alpha[self.binary_cols, :].T + self.eta @ W_beta_tri[self.binary_cols, :].T
        Omega = torch.tensor(
            random_polyagamma(torch.ones(temp.shape), temp),
            dtype=torch.get_default_dtype(),
        )
        StandNormals = torch.randn(self.n_responses, self.n_eta, dtype=self.responses.dtype)
        self.eta = sample_eta_mixed_nonig_jit(
            self.responses[:, self.continuous_cols],
            self.responses[:, self.binary_cols],
            W_beta_tri[self.continuous_cols, :],
            W_beta_tri[self.binary_cols, :],
            self.x_covs @ W_alpha[self.continuous_cols, :].T,
            self.x_covs @ W_alpha[self.binary_cols, :].T,
            self.log_sigma.exp().pow(-2),
            self.W_kappa,
            self.xi,
            Omega,
            StandNormals,
        )

    def sample_xi(self):
        W_zeta_tri = self.W_zeta.tril()
        temp = self.x_covs @ self.W_gamma.T + self.xi @ W_zeta_tri.T
        Omega = torch.tensor(
            random_polyagamma(torch.ones(temp.shape), temp),
            dtype=torch.get_default_dtype(),
        )
        StandNormals = torch.randn(self.n_responses, self.n_xi, dtype=self.responses.dtype)
        self.xi = sample_xi_combined_jit(
            self.z_variables,
            W_zeta_tri,
            self.x_covs @ self.W_gamma.T,
            self.eta @ self.W_kappa.T,
            Omega,
            StandNormals,
        )

    def impute(self):
        W_beta_tri = self.W_beta.tril()
        W_alpha = self.response_W_alpha(W_beta=W_beta_tri)
        response_temp = self.x_covs @ W_alpha.T + self.eta @ W_beta_tri.T
        response_temp[:, self.continuous_cols] += torch.randn(self.n_responses, self.n_cont, dtype=self.responses.dtype) * self.log_sigma.exp()
        response_temp[:, self.binary_cols] = torch.bernoulli(torch.sigmoid(response_temp[:, self.binary_cols]))
        self.responses[self.missing_indices] = response_temp[self.missing_indices]

    def _unpack_params(self, log_sigma, alpha0, B_eta, W_beta_reduced, W_gamma, W_zeta_reduced, W_kappa_reduced):
        W_beta = torch.zeros(self.n_items, self.n_eta, dtype=self.responses.dtype)
        W_beta[self.w_beta_mask] = W_beta_reduced
        W_zeta = torch.zeros(self.n_items, self.n_xi, dtype=self.responses.dtype)
        W_zeta[self.w_zeta_mask] = W_zeta_reduced
        W_kappa = torch.zeros(self.n_xi, self.n_eta, dtype=self.responses.dtype)
        W_kappa[self.w_kappa_mask] = W_kappa_reduced
        return log_sigma, alpha0, B_eta, W_beta, W_gamma, W_zeta, W_kappa

    def calcu_loglik(self, log_sigma, alpha0, B_eta, W_beta_reduced, W_gamma, W_zeta_reduced, W_kappa_reduced):
        log_sigma, alpha0, B_eta, W_beta, W_gamma, W_zeta, W_kappa = self._unpack_params(
            log_sigma, alpha0, B_eta, W_beta_reduced, W_gamma, W_zeta_reduced, W_kappa_reduced
        )
        W_alpha = self.response_W_alpha(W_beta=W_beta, alpha0=alpha0, B_eta=B_eta)
        temp = self.x_covs @ W_alpha.T + self.eta @ W_beta.tril().T
        loglik = MultivariateNormal(
            torch.zeros(self.n_cont, dtype=self.responses.dtype),
            covariance_matrix=torch.diag(log_sigma.exp().pow(2)),
        ).log_prob(self.responses[:, self.continuous_cols] - temp[:, self.continuous_cols]).sum()
        loglik += (
            self.responses[:, self.binary_cols] * temp[:, self.binary_cols]
            - torch.log1p(torch.exp(temp[:, self.binary_cols]))
        ).sum()
        temp_z = self.x_covs @ W_gamma.T + self.xi @ W_zeta.tril().T
        loglik += (self.z_variables * temp_z - torch.log1p(torch.exp(temp_z))).sum()
        loglik += Normal(0, 1).log_prob(self.xi - self.eta @ W_kappa.T).sum()
        loglik += Normal(0, 1).log_prob(self.eta).sum()
        return loglik

    def calcu_jacobian(self):
        inputs = (
            self.log_sigma,
            self.alpha0,
            self.B_eta,
            self.W_beta[self.w_beta_mask],
            self.W_gamma,
            self.W_zeta[self.w_zeta_mask],
            self.W_kappa[self.w_kappa_mask],
        )
        with torch.no_grad():
            jac_tuples = torch.autograd.functional.jacobian(self.calcu_loglik, inputs)
        return torch.cat([t.view(-1) for t in jac_tuples], dim=0)

    def calcu_loglik_vec(self, log_sigma, alpha0, B_eta, W_beta_reduced, W_gamma, W_zeta_reduced, W_kappa_reduced):
        log_sigma, alpha0, B_eta, W_beta, W_gamma, W_zeta, W_kappa = self._unpack_params(
            log_sigma, alpha0, B_eta, W_beta_reduced, W_gamma, W_zeta_reduced, W_kappa_reduced
        )
        W_alpha = self.response_W_alpha(W_beta=W_beta, alpha0=alpha0, B_eta=B_eta)
        temp = self.x_covs @ W_alpha.T + self.eta @ W_beta.tril().T
        loglik_vec = MultivariateNormal(
            torch.zeros(self.n_cont, dtype=self.responses.dtype),
            covariance_matrix=torch.diag(log_sigma.exp().pow(2)),
        ).log_prob(self.responses[:, self.continuous_cols] - temp[:, self.continuous_cols])
        loglik_vec += (
            self.responses[:, self.binary_cols] * temp[:, self.binary_cols]
            - torch.log1p(torch.exp(temp[:, self.binary_cols]))
        ).sum(1)
        temp_z = self.x_covs @ W_gamma.T + self.xi @ W_zeta.tril().T
        loglik_vec += (self.z_variables * temp_z - torch.log1p(torch.exp(temp_z))).sum(1)
        loglik_vec += Normal(0, 1).log_prob(self.xi - self.eta @ W_kappa.T).sum(1)
        loglik_vec += Normal(0, 1).log_prob(self.eta).sum(1)
        return loglik_vec

    def calcu_jacobian_per_sample(self):
        with torch.no_grad():
            jaco_efficient = jacfwd(self.calcu_loglik_vec, argnums=(0, 1, 2, 3, 4, 5, 6))(
                self.log_sigma,
                self.alpha0,
                self.B_eta,
                self.W_beta[self.w_beta_mask],
                self.W_gamma,
                self.W_zeta[self.w_zeta_mask],
                self.W_kappa[self.w_kappa_mask],
            )
        return torch.cat([x.view(self.n_responses, -1) for x in jaco_efficient], dim=1)

    def calcu_loglik_closure(self, inputs_vec):
        sizes = [
            self.n_cont,
            self.n_items,  # alpha0
            self.n_eta * self.n_nonint_covs,
            int(self.w_beta_mask.sum()),
            self.n_items * self.n_fixed_effects,
            int(self.w_zeta_mask.sum()),
            int(self.w_kappa_mask.sum()),
        ]
        log_sigma, alpha0_vec, B_eta_vec, W_beta_reduced, W_gamma_vec, W_zeta_reduced, W_kappa_reduced = inputs_vec.split(sizes)
        alpha0 = alpha0_vec.view(self.n_items, 1)
        B_eta = B_eta_vec.view(self.n_eta, self.n_nonint_covs)
        W_gamma = W_gamma_vec.view(self.n_items, self.n_fixed_effects)
        return self.calcu_loglik(log_sigma, alpha0, B_eta, W_beta_reduced, W_gamma, W_zeta_reduced, W_kappa_reduced)

    def calcu_hessian(self):
        inputs = (
            self.log_sigma,
            self.alpha0,
            self.B_eta,
            self.W_beta[self.w_beta_mask],
            self.W_gamma,
            self.W_zeta[self.w_zeta_mask],
            self.W_kappa[self.w_kappa_mask],
        )
        with torch.no_grad():
            hessian_tuples = torch.autograd.functional.hessian(
                self.calcu_loglik_closure,
                torch.cat([t.view(-1) for t in inputs]),
            )
        return hessian_tuples

    def infer(self, mis_copies=3, M=200, thinning=1, thinning2=5):
        params_num = (
            self.log_sigma.numel()
            + self.alpha0.numel()
            + self.B_eta.numel()
            + self.w_beta_mask.sum()
            + self.W_gamma.numel()
            + self.w_zeta_mask.sum()
            + self.w_kappa_mask.sum()
        )
        params_num = int(params_num)
        res1 = torch.zeros(params_num, params_num, dtype=self.responses.dtype)
        res2 = torch.zeros(params_num, dtype=self.responses.dtype)
        S_per_sample = torch.zeros(self.n_responses, params_num, dtype=self.responses.dtype)
        mis_info1_ave = torch.zeros(params_num, params_num, dtype=self.responses.dtype)
        mis_info2_ave = torch.zeros(params_num, dtype=self.responses.dtype)
        S_i_obs = torch.zeros(self.n_responses, params_num, dtype=self.responses.dtype)

        k_count = 1.0
        for i in range(M):
            if (i + 1) % 10 == 0:
                print(f"Sample {i + 1}/{M}")
            for _ in range(thinning):
                with torch.no_grad():
                    self.sample_eta()
                    self.sample_xi()
                    self.impute()
            jacobian_temp = self.calcu_jacobian()
            hessian_temp = self.calcu_hessian()
            res1 += -hessian_temp - torch.outer(jacobian_temp, jacobian_temp) - res1
            res2 += jacobian_temp - res2
            mis_info1_ave = mis_info1_ave + (res1 - mis_info1_ave) / k_count
            mis_info2_ave = mis_info2_ave + (res2 - mis_info2_ave) / k_count
            S_i_temp = self.calcu_jacobian_per_sample()
            S_per_sample += S_i_temp - S_per_sample
            S_i_obs = S_i_obs + (S_per_sample - S_i_obs) / k_count
            k_count += 1.0

        responses_all = []
        S_ij_all1 = []
        for _ in range(mis_copies):
            with torch.no_grad():
                self.impute()
            responses_all.append(self.responses.clone())
            for _ in range(thinning2):
                with torch.no_grad():
                    self.sample_eta()
                    self.sample_xi()
            S_ij_all1.append(self.calcu_jacobian_per_sample().clone())

        I_obs = mis_info1_ave + torch.outer(mis_info2_ave, mis_info2_ave)
        I_obs = (I_obs + I_obs.T) / 2
        I_obs_inv = I_obs.inverse()
        D_hat_i_all = S_i_obs @ I_obs_inv * self.n_responses
        Lambda_hat = (D_hat_i_all.T @ D_hat_i_all) / self.n_responses
        return responses_all, S_ij_all1, S_i_obs, D_hat_i_all, Lambda_hat, I_obs_inv
