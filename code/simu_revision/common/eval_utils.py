"""Evaluation utilities for the revision simulations."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd
import torch


def to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def result_beta(result: Dict) -> tuple[np.ndarray, np.ndarray | None]:
    beta_hat = to_numpy(result["beta_hat"])
    beta_vars = result.get("beta_vars")
    if beta_vars is None:
        return beta_hat, None
    return beta_hat, to_numpy(beta_vars)


def choose_truth(result: Dict, use_population_truth: bool = True) -> np.ndarray:
    if use_population_truth and result.get("true_mean_population") is not None:
        return to_numpy(result["true_mean_population"])
    if result.get("true_mean_sample") is not None:
        return to_numpy(result["true_mean_sample"])
    return to_numpy(result["true_mean"])


def summarize_method_results(
    results: Sequence[Dict],
    n_cont: int,
    use_population_truth: bool = True,
) -> pd.DataFrame:
    """Return grouped bias/RMSE/coverage summaries for one method."""
    if not results:
        raise ValueError("No results supplied.")

    beta_hats = []
    beta_vars = []
    truths = []
    runtimes = []
    failed = 0
    for res in results:
        if res.get("failed", False):
            failed += 1
            continue
        bh, bv = result_beta(res)
        beta_hats.append(bh)
        beta_vars.append(bv)
        truths.append(choose_truth(res, use_population_truth=use_population_truth))
        runtimes.append(float(res.get("runtime", np.nan)))

    beta_hats = np.asarray(beta_hats)
    truths = np.asarray(truths)
    errors = beta_hats - truths
    has_var = all(v is not None for v in beta_vars)
    beta_vars_arr = np.asarray(beta_vars) if has_var else None

    groups = {
        "continuous": np.arange(0, n_cont),
        "binary": np.arange(n_cont, beta_hats.shape[1]),
        "all": np.arange(0, beta_hats.shape[1]),
    }
    rows = []
    for group_name, idx in groups.items():
        err = errors[:, idx]
        row = {
            "method": results[0].get("method", "unknown"),
            "type": group_name,
            "n_reps_ok": beta_hats.shape[0],
            "n_reps_failed": failed,
            "bias": float(err.mean()),
            "abs_bias": float(np.abs(err).mean()),
            "rmse": float(np.sqrt((err ** 2).mean())),
            "ese": float(beta_hats[:, idx].std(axis=0, ddof=1).mean()),
            "runtime_mean": float(np.nanmean(runtimes)) if runtimes else np.nan,
        }
        if has_var:
            se = np.sqrt(np.maximum(beta_vars_arr[:, idx], 0.0))
            row["ase"] = float(se.mean())
            row["coverage"] = float((np.abs(err) <= 1.96 * se).mean())
        else:
            row["ase"] = np.nan
            row["coverage"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_per_variable(
    results: Sequence[Dict],
    n_cont: int,
    use_population_truth: bool = True,
) -> pd.DataFrame:
    beta_hats = []
    beta_vars = []
    truths = []
    failed = 0
    for res in results:
        if res.get("failed", False):
            failed += 1
            continue
        bh, bv = result_beta(res)
        beta_hats.append(bh)
        beta_vars.append(bv)
        truths.append(choose_truth(res, use_population_truth=use_population_truth))
    beta_hats = np.asarray(beta_hats)
    truths = np.asarray(truths)
    errors = beta_hats - truths
    has_var = all(v is not None for v in beta_vars)
    beta_vars_arr = np.asarray(beta_vars) if has_var else None

    rows = []
    for j in range(beta_hats.shape[1]):
        err = errors[:, j]
        row = {
            "method": results[0].get("method", "unknown"),
            "variable": j + 1,
            "type": "continuous" if j < n_cont else "binary",
            "n_reps_ok": beta_hats.shape[0],
            "n_reps_failed": failed,
            "bias": float(err.mean()),
            "abs_bias": float(np.abs(err).mean()),
            "rmse": float(np.sqrt((err ** 2).mean())),
            "ese": float(beta_hats[:, j].std(ddof=1)),
        }
        if has_var:
            se = np.sqrt(np.maximum(beta_vars_arr[:, j], 0.0))
            row["ase"] = float(se.mean())
            row["coverage"] = float((np.abs(err) <= 1.96 * se).mean())
        else:
            row["ase"] = np.nan
            row["coverage"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def load_pickle_results(paths: Iterable[Path]) -> List[Dict]:
    import pickle

    results = []
    for path in paths:
        with open(path, "rb") as f:
            results.append(pickle.load(f))
    return results
