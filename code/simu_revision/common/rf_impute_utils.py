"""Random-forest imputation utilities for Study II ML comparators.

This file intentionally avoids depending on the paper's torch model classes.  It
uses RandomForestRegressor for continuous columns and RandomForestClassifier for
binary columns.  The RF-MICE implementation uses predictive mean matching for
continuous variables and Bernoulli draws from RF class probabilities for binary
variables.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor


@dataclass
class RFImputeConfig:
    n_estimators: int = 100
    max_iter: int = 10
    tol: float = 1e-4
    min_obs: int = 5
    pmm_k: int = 5
    n_jobs: int = 1


def _as_float_array(Y) -> np.ndarray:
    out = np.asarray(Y, dtype=float).copy()
    if out.ndim != 2:
        raise ValueError("Y must be a 2D array.")
    return out


def initial_impute(Y, binary_cols: Sequence[int], random_state: int | None = None) -> np.ndarray:
    """Mean/mode initialization for a mixed data matrix with NaNs."""
    rng = np.random.default_rng(random_state)
    Y = _as_float_array(Y)
    Y_imp = Y.copy()
    binary_set = set(binary_cols)
    for j in range(Y.shape[1]):
        miss = np.isnan(Y_imp[:, j])
        obs = ~miss
        if not miss.any():
            continue
        if obs.sum() == 0:
            fill = 1.0 if j in binary_set else 0.0
            Y_imp[miss, j] = fill
            continue
        if j in binary_set:
            p = np.nanmean(Y_imp[:, j])
            # deterministic mode is more stable for missForest initialization;
            # stochasticity enters RF-MICE below.
            fill = 1.0 if p >= 0.5 else 0.0
            Y_imp[miss, j] = fill
        else:
            mean = np.nanmean(Y_imp[:, j])
            if not np.isfinite(mean):
                mean = 0.0
            Y_imp[miss, j] = mean
    return Y_imp


def _fit_rf_for_column(
    X_obs: np.ndarray,
    y_obs: np.ndarray,
    is_binary: bool,
    random_state: int,
    config: RFImputeConfig,
):
    if is_binary:
        # Degenerate columns occasionally occur in pilot runs.  Return None and
        # use the observed mode fallback.
        if np.unique(y_obs).size < 2:
            return None
        model = RandomForestClassifier(
            n_estimators=config.n_estimators,
            random_state=random_state,
            n_jobs=config.n_jobs,
            min_samples_leaf=2,
        )
    else:
        model = RandomForestRegressor(
            n_estimators=config.n_estimators,
            random_state=random_state,
            n_jobs=config.n_jobs,
            min_samples_leaf=2,
        )
    model.fit(X_obs, y_obs)
    return model


def missforest_impute(
    Y_masked,
    binary_cols: Sequence[int],
    config: RFImputeConfig | None = None,
    random_state: int | None = None,
) -> np.ndarray:
    """Single completed data set using an iterative missForest-style algorithm."""
    config = config or RFImputeConfig()
    rng = np.random.default_rng(random_state)
    Y = _as_float_array(Y_masked)
    Y_imp = initial_impute(Y, binary_cols, random_state=random_state)
    missing_cols = np.where(np.isnan(Y).any(axis=0))[0]
    # Classic missForest orders columns by increasing missingness.
    missing_cols = sorted(missing_cols, key=lambda c: np.isnan(Y[:, c]).mean())
    binary_set = set(binary_cols)

    prev_missing_values = Y_imp[np.isnan(Y)].copy()
    for it in range(config.max_iter):
        for j in missing_cols:
            miss = np.isnan(Y[:, j])
            obs = ~miss
            if miss.sum() == 0 or obs.sum() < config.min_obs:
                continue
            pred_cols = [k for k in range(Y.shape[1]) if k != j]
            X_obs = Y_imp[obs][:, pred_cols]
            y_obs = Y[obs, j]
            X_mis = Y_imp[miss][:, pred_cols]

            is_binary = j in binary_set
            model = _fit_rf_for_column(
                X_obs, y_obs, is_binary=is_binary,
                random_state=int(rng.integers(0, 2**31 - 1)),
                config=config,
            )
            if model is None:
                fill = 1.0 if np.nanmean(y_obs) >= 0.5 else 0.0
                Y_imp[miss, j] = fill
            else:
                Y_imp[miss, j] = model.predict(X_mis)
                if is_binary:
                    Y_imp[miss, j] = (Y_imp[miss, j] >= 0.5).astype(float)

        current_missing_values = Y_imp[np.isnan(Y)].copy()
        denom = np.linalg.norm(prev_missing_values) + 1e-12
        rel_change = np.linalg.norm(current_missing_values - prev_missing_values) / denom
        if rel_change < config.tol:
            break
        prev_missing_values = current_missing_values

    for j in binary_cols:
        Y_imp[:, j] = (Y_imp[:, j] >= 0.5).astype(float)
    return Y_imp


def _predictive_mean_matching(
    y_obs: np.ndarray,
    pred_obs: np.ndarray,
    pred_mis: np.ndarray,
    rng: np.random.Generator,
    k: int = 5,
) -> np.ndarray:
    """PMM donor draws for continuous variables."""
    k = max(1, min(k, len(y_obs)))
    out = np.empty(len(pred_mis), dtype=float)
    for i, pred in enumerate(pred_mis):
        nearest = np.argpartition(np.abs(pred_obs - pred), kth=k - 1)[:k]
        out[i] = y_obs[rng.choice(nearest)]
    return out


def rf_mice_impute(
    Y_masked,
    binary_cols: Sequence[int],
    m: int = 20,
    burnin: int = 5,
    config: RFImputeConfig | None = None,
    random_state: int | None = None,
) -> List[np.ndarray]:
    """Random-forest MICE with stochastic draws.

    Each completed data set is obtained after ``burnin + config.max_iter``
    chained-equation sweeps from a fresh initialization.
    """
    config = config or RFImputeConfig(max_iter=10)
    Y = _as_float_array(Y_masked)
    binary_set = set(binary_cols)
    missing_cols = np.where(np.isnan(Y).any(axis=0))[0]
    rng_global = np.random.default_rng(random_state)
    completed = []

    for draw in range(m):
        seed = int(rng_global.integers(0, 2**31 - 1))
        rng = np.random.default_rng(seed)
        Y_imp = initial_impute(Y, binary_cols, random_state=seed)

        for sweep in range(burnin + config.max_iter):
            # Randomize variable order to reduce deterministic cycling.
            cols = np.array(missing_cols)
            rng.shuffle(cols)
            for j in cols:
                miss = np.isnan(Y[:, j])
                obs = ~miss
                if miss.sum() == 0 or obs.sum() < config.min_obs:
                    continue
                pred_cols = [k for k in range(Y.shape[1]) if k != j]
                X_obs = Y_imp[obs][:, pred_cols]
                y_obs = Y[obs, j]
                X_mis = Y_imp[miss][:, pred_cols]
                is_binary = j in binary_set

                model = _fit_rf_for_column(
                    X_obs, y_obs, is_binary=is_binary,
                    random_state=int(rng.integers(0, 2**31 - 1)),
                    config=config,
                )
                if model is None:
                    if is_binary:
                        p = float(np.nanmean(y_obs))
                        Y_imp[miss, j] = rng.binomial(1, p, size=miss.sum())
                    else:
                        Y_imp[miss, j] = rng.choice(y_obs, size=miss.sum(), replace=True)
                    continue

                if is_binary:
                    p = model.predict_proba(X_mis)[:, 1]
                    p = np.clip(p, 1e-6, 1 - 1e-6)
                    Y_imp[miss, j] = rng.binomial(1, p)
                else:
                    pred_obs = model.predict(X_obs)
                    pred_mis = model.predict(X_mis)
                    Y_imp[miss, j] = _predictive_mean_matching(
                        y_obs=y_obs,
                        pred_obs=pred_obs,
                        pred_mis=pred_mis,
                        rng=rng,
                        k=config.pmm_k,
                    )

        for j in binary_cols:
            Y_imp[:, j] = (Y_imp[:, j] >= 0.5).astype(float)
        completed.append(Y_imp.copy())
    return completed


def rubin_mean_analysis(completed_datasets: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Rubin-combined marginal means and variances for completed data sets."""
    if len(completed_datasets) < 2:
        raise ValueError("Rubin variance requires at least two completed data sets.")
    mats = [np.asarray(Y, dtype=float) for Y in completed_datasets]
    n = mats[0].shape[0]
    theta_m = np.stack([Y.mean(axis=0) for Y in mats])
    u_m = np.stack([Y.var(axis=0, ddof=1) / n for Y in mats])
    m = len(mats)
    theta_bar = theta_m.mean(axis=0)
    within = u_m.mean(axis=0)
    between = theta_m.var(axis=0, ddof=1)
    total = within + (1.0 + 1.0 / m) * between
    return theta_bar, total
