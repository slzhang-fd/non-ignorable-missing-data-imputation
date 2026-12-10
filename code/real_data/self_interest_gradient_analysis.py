"""
Self-interest gradient analysis for the ESS Justice/Fairness application.

This post-analysis script uses the fitted MNAR-MI result pickle files already
created by the model-fitting pipeline. It does not refit the imputation model.

Main estimand, by country c:

    SelfInterestGap_c = P(G18 top incomes unfairly high | low household income, c)
                        - P(G18 top incomes unfairly high | high household income, c)

The default low/high income definitions are fixed thresholds on the transformed
household-income score used in response_xcov_data.csv:

    low income  = hinctnta <= 0.30     if hinctnta is on a 0-1 scale
    high income = hinctnta >= 0.70

If the input appears to use an original decile scale, the script automatically
uses thresholds corresponding to the bottom and top three deciles: low <= 2
and high >= 7 for a 0--9 scale, or low <= 3 and high >= 8 for a 1--10 scale.
You can override these with --low-threshold and --high-threshold. A quantile-based
option is also available:

    --grouping quantile --low-quantile 0.30 --high-quantile 0.70

Default G18 transformation follows the existing application scripts:

    top incomes unfairly high = 1(topinfr > 0.45)

Outputs include country-level CSVs and figures comparing complete-case and
MNAR-MI self-interest gaps.

Example:
    python self_interest_gradient_analysis.py \
        --data response_xcov_data.csv \
        --weights post_weights.csv \
        --result-dir res_real_aic \
        --result-prefix K41_cntry_rep \
        --fit-reps 0 1 \
        --output-dir results/self_interest_gradient
"""

from __future__ import annotations

import argparse
import math
import pickle
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch


COUNTRY_NAMES: List[str] = [
    "AT", "BE", "BG", "CH", "CY", "CZ", "DE", "DK", "EE", "ES",
    "FI", "FR", "GB", "HR", "HU", "IE", "IS", "IT", "LT", "LV",
    "ME", "NL", "NO", "PL", "PT", "RS", "SE", "SI", "SK",
]


# -----------------------------------------------------------------------------
# Generic utilities
# -----------------------------------------------------------------------------


def _as_double_tensor(x) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().double()
    return torch.as_tensor(x, dtype=torch.double)


def weighted_mean(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    denom = weights.sum()
    if denom <= 0:
        return torch.tensor(float("nan"), dtype=torch.double)
    return (values * weights).sum() / denom


def weighted_quantile(values: torch.Tensor, weights: torch.Tensor, q: float) -> float:
    """Weighted quantile for one-dimensional tensors, ignoring NaNs."""
    values = _as_double_tensor(values)
    weights = _as_double_tensor(weights)
    keep = torch.isfinite(values) & torch.isfinite(weights) & (weights > 0)
    if keep.sum() == 0:
        return float("nan")
    v = values[keep].numpy()
    w = weights[keep].numpy()
    order = np.argsort(v)
    v = v[order]
    w = w[order]
    cw = np.cumsum(w)
    cutoff = q * cw[-1]
    return float(v[np.searchsorted(cw, cutoff, side="left")])


def transform_top_unfair(y: torch.Tensor, threshold: float = 0.45) -> torch.Tensor:
    """G18 analysis transformation: 1(topinfr > threshold)."""
    return (_as_double_tensor(y) > threshold).double()


def safe_se_from_var(var: Union[torch.Tensor, float]) -> float:
    val = float(var)
    if val < 0 and abs(val) < 1e-10:
        val = 0.0
    return math.sqrt(val) if val >= 0 else float("nan")


def load_weights(path: Path) -> torch.Tensor:
    weights_df = pd.read_csv(path)
    if weights_df.shape[1] < 2:
        raise ValueError("The weights file should have at least two columns: country id and weight.")
    return torch.as_tensor(weights_df.iloc[:, :2].values, dtype=torch.double)


def load_raw_by_country(data_path: Path) -> Tuple[pd.DataFrame, List[str], Dict[int, torch.Tensor]]:
    responses = pd.read_csv(data_path)
    if "cntry" not in responses.columns:
        raise ValueError("The data file must contain a 'cntry' column with integer country IDs 0,...,28.")

    # The fitting script drops cntry and uses values[:, :20].
    response_cols = list(responses.columns[1:21])
    if len(response_cols) != 20:
        raise ValueError(f"Expected 20 response columns after 'cntry', found {len(response_cols)}.")

    raw_by_country: Dict[int, torch.Tensor] = {}
    for country_id in range(len(COUNTRY_NAMES)):
        subset = responses.loc[responses["cntry"] == country_id, response_cols]
        raw_by_country[country_id] = torch.as_tensor(subset.values, dtype=torch.double)
    return responses, response_cols, raw_by_country


def weights_for_country(weights: torch.Tensor, country_id: int) -> torch.Tensor:
    w = weights[weights[:, 0] == country_id, 1].clone().double()
    if w.numel() == 0:
        raise ValueError(f"No weights found for country id {country_id}.")
    if torch.any(w < 0):
        raise ValueError(f"Negative weights found for country id {country_id}.")
    return w


def load_result_pickle(
    result_dir: Path, result_prefix: str, fit_rep: int, country_id: int
) -> Optional[Tuple[List[torch.Tensor], List[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Load result pickle and return pieces needed for post-analysis.

    Expected tuple start:
        responses_all, S_ij_all1, S_i_obs, D_hat_i_all, Lambda_hat, ...
    """
    file_path = result_dir / f"{result_prefix}{fit_rep}_{country_id}.pkl"
    if not file_path.exists():
        warnings.warn(f"Missing result file: {file_path}")
        return None

    with file_path.open("rb") as f:
        result = pickle.load(f)

    if len(result) < 5:
        raise ValueError(f"Unexpected pickle structure in {file_path}; length={len(result)}")

    responses_all = [_as_double_tensor(x) for x in result[0]]
    S_ij_all1 = [_as_double_tensor(x) for x in result[1]]
    S_i_obs = _as_double_tensor(result[2])
    D_hat_i_all = _as_double_tensor(result[3])
    Lambda_hat = _as_double_tensor(result[4])
    return responses_all, S_ij_all1, S_i_obs, D_hat_i_all, Lambda_hat


def _covariance_from_rw_formula(
    U_i_m_all: List[torch.Tensor],
    S_ij_all1: List[torch.Tensor],
    S_i_obs: torch.Tensor,
    D_hat_i_all: torch.Tensor,
    Lambda_hat: torch.Tensor,
    weights_norm: torch.Tensor,
) -> torch.Tensor:
    """Robins-Wang style covariance matrix for custom estimating equations.

    The estimating functions U_i_m_all should be scaled so that the derivative of
    the weighted estimating equation with respect to the target parameter is -I.
    """
    if len(U_i_m_all) == 0:
        raise ValueError("No estimating-function copies supplied.")

    copy_num = min(len(U_i_m_all), len(S_ij_all1))
    if copy_num < len(U_i_m_all) or copy_num < len(S_ij_all1):
        warnings.warn(f"Using first {copy_num} copies because imputation and score-copy counts differ.")
    U_i_m_all = U_i_m_all[:copy_num]
    S_ij_all1 = S_ij_all1[:copy_num]

    U_i_bar = sum(U_i_m_all) / copy_num
    # Equations S9-S10 of the supplement: the complete-data term carries the squared weights, and the terms
    # from the estimation of the imputation model, which is fitted without weights, are scaled by 1 / N.
    Omega_c_hat = U_i_bar.T @ (U_i_bar.T * weights_norm.square()).T

    q = U_i_bar.shape[1]
    p = Lambda_hat.shape[0]
    kappa_hat = torch.zeros(q, p, dtype=torch.double)
    for U_i_m, S_ij in zip(U_i_m_all, S_ij_all1):
        kappa_hat += (U_i_m.T / U_i_m.shape[0]) @ (S_ij - S_i_obs)
    kappa_hat /= copy_num

    temp = kappa_hat @ D_hat_i_all.T @ (U_i_bar.T * weights_norm).T / U_i_bar.shape[0]
    Omega_hat = Omega_c_hat + kappa_hat @ Lambda_hat @ kappa_hat.T / U_i_bar.shape[0] + temp + temp.T
    return Omega_hat


# -----------------------------------------------------------------------------
# Income grouping and core estimators
# -----------------------------------------------------------------------------


def infer_default_income_thresholds(all_income_values: torch.Tensor) -> Tuple[float, float, str]:
    """Infer fixed low/high thresholds from the apparent income scale.

    In the manuscript F41 is coded 0=lowest,...,9=highest, while the stored
    response_xcov_data.csv may use a normalized 0--1 version.  The defaults aim
    to select bottom/top three income deciles in either representation.
    """
    values = all_income_values[torch.isfinite(all_income_values)]
    if values.numel() == 0:
        return 0.30, 0.70, "normalized_0_1"
    max_val = float(values.max())
    min_val = float(values.min())
    if max_val <= 1.5 and min_val >= -0.05:
        return 0.30, 0.70, "normalized_0_1"
    if min_val < 0.5 and max_val <= 9.5:
        return 2.0, 7.0, "decile_0_9"
    return 3.0, 8.0, "decile_1_10"


def group_masks_from_income(
    income: torch.Tensor,
    weights_norm: torch.Tensor,
    grouping: str,
    low_threshold: float,
    high_threshold: float,
    low_quantile: float,
    high_quantile: float,
) -> Tuple[torch.Tensor, torch.Tensor, float, float]:
    """Return low/high income masks and the thresholds actually used."""
    income = _as_double_tensor(income)
    if grouping == "fixed":
        q_low = low_threshold
        q_high = high_threshold
    elif grouping == "quantile":
        q_low = weighted_quantile(income, weights_norm, low_quantile)
        q_high = weighted_quantile(income, weights_norm, high_quantile)
    else:
        raise ValueError("grouping must be 'fixed' or 'quantile'.")

    low = torch.isfinite(income) & (income <= q_low)
    high = torch.isfinite(income) & (income >= q_high)
    return low.double(), high.double(), float(q_low), float(q_high)


def simple_cc_gap_se(
    top_raw: torch.Tensor,
    income_raw: torch.Tensor,
    weights_norm: torch.Tensor,
    low_threshold: float,
    high_threshold: float,
    grouping: str,
    low_quantile: float,
    high_quantile: float,
    top_threshold: float,
) -> Dict[str, float]:
    """Approximate design-style SE for the complete-case low-high contrast."""
    R = torch.isfinite(top_raw) & torch.isfinite(income_raw)
    if R.sum() == 0:
        return {
            "cc_se_p_low": float("nan"),
            "cc_se_p_high": float("nan"),
            "cc_se_gap": float("nan"),
        }
    w_cc = weights_norm[R]
    income_cc = income_raw[R]
    top_cc = transform_top_unfair(top_raw[R], top_threshold)
    low, high, _, _ = group_masks_from_income(
        income_cc, w_cc / w_cc.sum(), grouping, low_threshold, high_threshold,
        low_quantile, high_quantile,
    )

    def se_prop(mask: torch.Tensor) -> float:
        mask_bool = mask.bool()
        if mask_bool.sum() == 0:
            return float("nan")
        w = w_cc[mask_bool]
        y = top_cc[mask_bool]
        p = weighted_mean(y, w)
        var = p * (1.0 - p) * (w.square().sum() / w.sum().square())
        return safe_se_from_var(var)

    se_low = se_prop(low)
    se_high = se_prop(high)
    if math.isfinite(se_low) and math.isfinite(se_high):
        se_gap = math.sqrt(se_low ** 2 + se_high ** 2)
    else:
        se_gap = float("nan")
    return {"cc_se_p_low": se_low, "cc_se_p_high": se_high, "cc_se_gap": se_gap}


def self_interest_one_fit(
    raw_country: torch.Tensor,
    responses_all: List[torch.Tensor],
    response_cols: List[str],
    weights: torch.Tensor,
    income_var: str,
    top_var: str,
    grouping: str,
    low_threshold: float,
    high_threshold: float,
    low_quantile: float,
    high_quantile: float,
    top_threshold: float,
    S_ij_all1: Optional[List[torch.Tensor]] = None,
    S_i_obs: Optional[torch.Tensor] = None,
    D_hat_i_all: Optional[torch.Tensor] = None,
    Lambda_hat: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Compute complete-case and MNAR-MI self-interest gap for one country/fit."""
    income_idx = response_cols.index(income_var)
    top_idx = response_cols.index(top_var)

    income_raw = _as_double_tensor(raw_country[:, income_idx])
    top_raw = _as_double_tensor(raw_country[:, top_idx])
    weights = _as_double_tensor(weights)
    weights_norm = weights / weights.sum()

    R_income = torch.isfinite(income_raw)
    R_top = torch.isfinite(top_raw)
    R_cc = R_income & R_top
    cc_exclusion_rate = 1.0 - float((weights_norm * R_cc.double()).sum())

    # ----------------------------------------------------------------
    # Determine income cutpoints ONCE from the country's
    # income-observed subsample (univariate; respondents with hinctnta
    # observed, regardless of topinfr).  The same cutpoints are then
    # applied to the CC and MNAR-MI estimates, so the low/high income
    # classification is fixed and non-random.  We use the income-only
    # anchor (rather than the bivariate income-and-topinfr CC subset)
    # because the classification is a property of the country's
    # income distribution and should not depend on the topinfr
    # missingness pattern.
    # ----------------------------------------------------------------
    if grouping == "fixed":
        cut_low, cut_high = float(low_threshold), float(high_threshold)
    elif grouping == "quantile":
        if R_income.sum() > 0:
            w_anchor = weights_norm[R_income]
            w_anchor = w_anchor / w_anchor.sum()
            cut_low = weighted_quantile(income_raw[R_income], w_anchor, low_quantile)
            cut_high = weighted_quantile(income_raw[R_income], w_anchor, high_quantile)
        else:
            cut_low, cut_high = float(low_threshold), float(high_threshold)
    else:
        raise ValueError("grouping must be 'fixed' or 'quantile'.")

    # Complete-case estimate, using only respondents observed on both variables.
    if R_cc.sum() > 0:
        w_cc = weights_norm[R_cc]
        w_cc_norm = w_cc / w_cc.sum()
        income_cc = income_raw[R_cc]
        top_cc = transform_top_unfair(top_raw[R_cc], top_threshold)
        low_cc = (torch.isfinite(income_cc) & (income_cc <= cut_low)).double()
        high_cc = (torch.isfinite(income_cc) & (income_cc >= cut_high)).double()
        pi_low_cc = float((w_cc_norm * low_cc).sum())
        pi_high_cc = float((w_cc_norm * high_cc).sum())
        if pi_low_cc > 0:
            p_low_cc = float((w_cc_norm * low_cc * top_cc).sum() / (w_cc_norm * low_cc).sum())
        else:
            p_low_cc = float("nan")
        if pi_high_cc > 0:
            p_high_cc = float((w_cc_norm * high_cc * top_cc).sum() / (w_cc_norm * high_cc).sum())
        else:
            p_high_cc = float("nan")
        gap_cc = p_low_cc - p_high_cc if math.isfinite(p_low_cc) and math.isfinite(p_high_cc) else float("nan")
        cc_se = simple_cc_gap_se(
            top_raw=top_raw,
            income_raw=income_raw,
            weights_norm=weights_norm,
            low_threshold=cut_low,
            high_threshold=cut_high,
            grouping="fixed",
            low_quantile=low_quantile,
            high_quantile=high_quantile,
            top_threshold=top_threshold,
        )
        cc_n = int(R_cc.sum().item())
        cc_low_cut, cc_high_cut = cut_low, cut_high
    else:
        p_low_cc = p_high_cc = gap_cc = float("nan")
        pi_low_cc = pi_high_cc = float("nan")
        cc_low_cut = cc_high_cut = float("nan")
        cc_se = {"cc_se_p_low": float("nan"), "cc_se_p_high": float("nan"), "cc_se_gap": float("nan")}
        cc_n = 0

    # MNAR-MI pooled estimating equation quantities, using the SAME
    # cut_low / cut_high derived from the CC subsample above.
    low_all: List[torch.Tensor] = []
    high_all: List[torch.Tensor] = []
    top_all: List[torch.Tensor] = []

    income_obs_trans = income_raw.clone()
    top_obs_trans = transform_top_unfair(top_raw, top_threshold)

    for completed in responses_all:
        completed = _as_double_tensor(completed)
        income_m = completed[:, income_idx].clone()
        top_m = transform_top_unfair(completed[:, top_idx], top_threshold)

        # Preserve actually observed cells exactly; use imputations only where missing.
        income_m = torch.where(R_income, income_obs_trans, income_m)
        top_m = torch.where(R_top, torch.nan_to_num(top_obs_trans, nan=0.0), top_m)

        finite_inc = torch.isfinite(income_m)
        low_m = (finite_inc & (income_m <= cut_low)).double()
        high_m = (finite_inc & (income_m >= cut_high)).double()
        low_all.append(low_m)
        high_all.append(high_m)
        top_all.append(top_m)

    M = len(responses_all)
    low_bar = sum(low_all) / M
    high_bar = sum(high_all) / M
    low_top_bar = sum([l * t for l, t in zip(low_all, top_all)]) / M
    high_top_bar = sum([h * t for h, t in zip(high_all, top_all)]) / M

    pi_low = float((weights_norm * low_bar).sum())
    pi_high = float((weights_norm * high_bar).sum())
    p_low = float((weights_norm * low_top_bar).sum() / (weights_norm * low_bar).sum()) if pi_low > 0 else float("nan")
    p_high = float((weights_norm * high_top_bar).sum() / (weights_norm * high_bar).sum()) if pi_high > 0 else float("nan")
    gap = p_low - p_high if math.isfinite(p_low) and math.isfinite(p_high) else float("nan")

    gap_change = gap - gap_cc if math.isfinite(gap) and math.isfinite(gap_cc) else float("nan")
    cc_minus_mnar_gap = gap_cc - gap if math.isfinite(gap) and math.isfinite(gap_cc) else float("nan")

    out: Dict[str, float] = {
        "grouping": grouping,
        "low_threshold_used": float(cut_low),
        "high_threshold_used": float(cut_high),
        "low_threshold_used_cc": float(cc_low_cut),
        "high_threshold_used_cc": float(cc_high_cut),
        "cc_exclusion_rate": cc_exclusion_rate,
        "cc_n_unweighted": cc_n,
        "mnar_p_low": p_low,
        "mnar_p_high": p_high,
        "mnar_gap_low_minus_high": gap,
        "mnar_low_group_share": pi_low,
        "mnar_high_group_share": pi_high,
        "cc_p_low": p_low_cc,
        "cc_p_high": p_high_cc,
        "cc_gap_low_minus_high": gap_cc,
        "cc_low_group_share_among_cc": pi_low_cc,
        "cc_high_group_share_among_cc": pi_high_cc,
        "gap_change_mnar_minus_cc": gap_change,
        "gap_exaggeration_cc_minus_mnar": cc_minus_mnar_gap,
        "n_imputations": M,
    }
    out.update(cc_se)

    if (
        pi_low > 0 and pi_high > 0 and S_ij_all1 is not None and S_i_obs is not None
        and D_hat_i_all is not None and Lambda_hat is not None
    ):
        U_i_m_all: List[torch.Tensor] = []
        for low_m, high_m, top_m in zip(low_all, high_all, top_all):
            u_low = low_m * (top_m - p_low) / pi_low
            u_high = high_m * (top_m - p_high) / pi_high
            u_pi_low = low_m - pi_low
            u_pi_high = high_m - pi_high
            U_i_m_all.append(torch.stack([u_low, u_high, u_pi_low, u_pi_high], dim=1))
        try:
            cov_theta = _covariance_from_rw_formula(
                U_i_m_all=U_i_m_all,
                S_ij_all1=S_ij_all1,
                S_i_obs=S_i_obs,
                D_hat_i_all=D_hat_i_all,
                Lambda_hat=Lambda_hat,
                weights_norm=weights_norm,
            )
            cov_theta = (cov_theta + cov_theta.T) / 2
            grad_gap = torch.tensor([1.0, -1.0, 0.0, 0.0], dtype=torch.double)
            out.update(
                {
                    "se_mnar_p_low": safe_se_from_var(cov_theta[0, 0]),
                    "se_mnar_p_high": safe_se_from_var(cov_theta[1, 1]),
                    "se_mnar_low_group_share": safe_se_from_var(cov_theta[2, 2]),
                    "se_mnar_high_group_share": safe_se_from_var(cov_theta[3, 3]),
                    "se_mnar_gap_low_minus_high": safe_se_from_var(grad_gap @ cov_theta @ grad_gap),
                }
            )
            if math.isfinite(out["se_mnar_gap_low_minus_high"]) and math.isfinite(out.get("cc_se_gap", float("nan"))):
                out["se_gap_change_approx"] = math.sqrt(
                    out["se_mnar_gap_low_minus_high"] ** 2 + out["cc_se_gap"] ** 2
                )
        except Exception as exc:  # pragma: no cover
            warnings.warn(f"Could not compute RW-style SE for self-interest gap: {exc}")

    return out


# -----------------------------------------------------------------------------
# Aggregation, percent columns, and plotting
# -----------------------------------------------------------------------------


def aggregate_fit_replications(df: pd.DataFrame, variance_method: str = "mean") -> pd.DataFrame:
    id_cols = ["country_id", "country", "income_var", "top_var", "grouping"]
    numeric_cols = [
        c for c in df.columns
        if c not in id_cols + ["fit_rep"] and pd.api.types.is_numeric_dtype(df[c])
    ]
    grouped = df.groupby(id_cols, dropna=False)
    mean_df = grouped[numeric_cols].mean().reset_index()
    mean_df["n_fit_reps"] = grouped["fit_rep"].nunique().values

    point_cols = [
        "mnar_p_low", "mnar_p_high", "mnar_gap_low_minus_high",
        "cc_p_low", "cc_p_high", "cc_gap_low_minus_high",
        "gap_change_mnar_minus_cc", "gap_exaggeration_cc_minus_mnar",
    ]
    existing_point_cols = [c for c in point_cols if c in df.columns]
    if existing_point_cols:
        sd_df = grouped[existing_point_cols].std(ddof=1).reset_index()
        sd_df = sd_df.rename(columns={c: f"mc_sd_{c}" for c in existing_point_cols})
        mean_df = mean_df.merge(sd_df, on=id_cols, how="left")

    se_cols = [c for c in df.columns if c.startswith("se_") or c.startswith("cc_se_")]
    if se_cols and variance_method != "mean":
        if variance_method == "min":
            se_agg = grouped[se_cols].min().reset_index()
        elif variance_method == "max":
            se_agg = grouped[se_cols].max().reset_index()
        elif variance_method == "median":   # median SE across the fits
            se_agg = grouped[se_cols].median().reset_index()
        else:
            raise ValueError("variance_method must be mean, min, max, or median.")
        mean_df = mean_df.drop(columns=[c for c in se_cols if c in mean_df.columns])
        mean_df = mean_df.merge(se_agg, on=id_cols, how="left")

    return mean_df


def add_percentage_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    pct_cols = [
        "cc_exclusion_rate",
        "mnar_p_low", "mnar_p_high", "mnar_gap_low_minus_high",
        "mnar_low_group_share", "mnar_high_group_share",
        "cc_p_low", "cc_p_high", "cc_gap_low_minus_high",
        "cc_low_group_share_among_cc", "cc_high_group_share_among_cc",
        "gap_change_mnar_minus_cc", "gap_exaggeration_cc_minus_mnar",
        "se_mnar_p_low", "se_mnar_p_high", "se_mnar_gap_low_minus_high",
        "cc_se_p_low", "cc_se_p_high", "cc_se_gap", "se_gap_change_approx",
        "mc_sd_mnar_p_low", "mc_sd_mnar_p_high", "mc_sd_mnar_gap_low_minus_high",
        "mc_sd_cc_p_low", "mc_sd_cc_p_high", "mc_sd_cc_gap_low_minus_high",
        "mc_sd_gap_change_mnar_minus_cc", "mc_sd_gap_exaggeration_cc_minus_mnar",
    ]
    for col in pct_cols:
        if col in df.columns:
            df[f"{col}_pct"] = 100.0 * df[col]
    return df


def plot_low_high_mnar(df: pd.DataFrame, output_path: Path) -> None:
    plot_df = df.sort_values("mnar_gap_low_minus_high", ascending=True).reset_index(drop=True)
    y = np.arange(plot_df.shape[0])
    p_low = 100.0 * plot_df["mnar_p_low"].to_numpy()
    p_high = 100.0 * plot_df["mnar_p_high"].to_numpy()

    fig, ax = plt.subplots(figsize=(9, 10))
    for i in range(plot_df.shape[0]):
        ax.plot([p_high[i], p_low[i]], [y[i], y[i]], marker="o")
    ax.axvline(0, linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["country"].tolist())
    ax.set_xlabel("Estimated probability of judging top incomes unfairly high (%)")
    ax.set_title("MNAR-MI self-interest gradient: low- versus high-income groups")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_gap_forest(df: pd.DataFrame, output_path: Path, orientation: str = "horizontal") -> None:
    """Forest plot comparing complete-case and MNAR-MI self-interest gaps with 95% CIs.

    orientation="horizontal" lays the figure down (countries on the x-axis); "vertical"
    stacks countries on the y-axis.
    """
    plot_df = df.sort_values("mnar_gap_low_minus_high", ascending=True).reset_index(drop=True)
    idx = np.arange(plot_df.shape[0])

    mnar = 100.0 * plot_df["mnar_gap_low_minus_high"].to_numpy()
    cc = 100.0 * plot_df["cc_gap_low_minus_high"].to_numpy()
    se_m = (
        100.0 * plot_df["se_mnar_gap_low_minus_high"].to_numpy()
        if "se_mnar_gap_low_minus_high" in plot_df.columns
        else np.full_like(mnar, np.nan)
    )
    se_c = (
        100.0 * plot_df["cc_se_gap"].to_numpy()
        if "cc_se_gap" in plot_df.columns
        else np.full_like(cc, np.nan)
    )
    excl_pct = 100.0 * plot_df["cc_exclusion_rate"].to_numpy()
    tick_labels = [f"{c}  ({e:.1f}%)" for c, e in zip(plot_df["country"].tolist(), excl_pct)]
    offset = 0.18
    cc_color = "#888888"

    if orientation == "horizontal":
        fig, ax = plt.subplots(figsize=(7.5, 2.6))
        ax.axhline(0, color="grey", linewidth=0.8, linestyle="--")
        ax.errorbar(
            idx - offset, cc, yerr=1.96 * se_c,
            fmt="s", color=cc_color, ecolor=cc_color,
            markersize=2.6, elinewidth=0.6, capsize=1.6, label="Complete case",
        )
        ax.errorbar(
            idx + offset, mnar, yerr=1.96 * se_m,
            fmt="o", color="black", ecolor="black",
            markersize=2.6, elinewidth=0.6, capsize=1.6, label="MNAR-MI",
        )
        ax.set_xticks(idx)
        ax.set_xticklabels(tick_labels, rotation=60, ha="right", fontsize=6.5)
        ax.set_ylabel("Self-interest gap (percentage points)", fontsize=8.5, labelpad=4)
    elif orientation == "vertical":
        fig, ax = plt.subplots(figsize=(5.0, 7.5))
        ax.axvline(0, color="grey", linewidth=0.8, linestyle="--")
        ax.errorbar(
            cc, idx - offset, xerr=1.96 * se_c,
            fmt="s", color=cc_color, ecolor=cc_color,
            markersize=3.0, elinewidth=0.7, capsize=2, label="Complete case",
        )
        ax.errorbar(
            mnar, idx + offset, xerr=1.96 * se_m,
            fmt="o", color="black", ecolor="black",
            markersize=3.0, elinewidth=0.7, capsize=2, label="MNAR-MI",
        )
        ax.set_yticks(idx)
        ax.set_yticklabels(tick_labels, fontsize=8)
        ax.set_xlabel("Self-interest gap (percentage points)", fontsize=9, labelpad=4)
    else:
        raise ValueError("orientation must be 'horizontal' or 'vertical'.")

    ax.tick_params(axis="both", labelsize=7.5, length=0)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    legend_loc = "upper left" if orientation == "horizontal" else "best"
    ax.legend(fontsize=7.5, loc=legend_loc, frameon=False, handletextpad=0.4, borderaxespad=0.4)
    if orientation == "vertical":
        ax.set_title("Self-interest gap in perceived top-income unfairness", fontsize=9, pad=8)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_cc_vs_mnar_gap(df: pd.DataFrame, output_path: Path) -> None:
    x = 100.0 * df["cc_gap_low_minus_high"].to_numpy()
    y = 100.0 * df["mnar_gap_low_minus_high"].to_numpy()
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(x, y)
    lim_min = np.nanmin([x.min(), y.min(), 0.0]) - 2.0
    lim_max = np.nanmax([x.max(), y.max(), 0.0]) + 2.0
    ax.plot([lim_min, lim_max], [lim_min, lim_max], linewidth=1)
    ax.axhline(0, linewidth=1)
    ax.axvline(0, linewidth=1)
    ax.set_xlim(lim_min, lim_max)
    ax.set_ylim(lim_min, lim_max)
    ax.set_xlabel("Complete-case self-interest gap (percentage points)")
    ax.set_ylabel("MNAR-MI self-interest gap (percentage points)")
    ax.set_title("Complete-case versus MNAR-MI self-interest gaps")

    lab_df = df.reindex(df["gap_exaggeration_cc_minus_mnar"].abs().sort_values(ascending=False).index).head(8)
    for _, row in lab_df.iterrows():
        ax.annotate(row["country"], (100.0 * row["cc_gap_low_minus_high"], 100.0 * row["mnar_gap_low_minus_high"]))
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_gap_change(df: pd.DataFrame, output_path: Path, top_n: int = 12) -> None:
    plot_df = df.reindex(df["gap_exaggeration_cc_minus_mnar"].abs().sort_values(ascending=False).index).head(top_n)
    plot_df = plot_df.sort_values("gap_exaggeration_cc_minus_mnar", ascending=True)
    y = np.arange(plot_df.shape[0])
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(y, 100.0 * plot_df["gap_exaggeration_cc_minus_mnar"].to_numpy())
    ax.axvline(0, linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["country"].tolist())
    ax.set_xlabel("CC gap minus MNAR-MI gap (percentage points)")
    ax.set_title("Largest changes in the self-interest gap after MNAR-MI")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def save_top_table(df: pd.DataFrame, output_path: Path, top_n: int = 8) -> None:
    table = df.reindex(df["gap_exaggeration_cc_minus_mnar"].abs().sort_values(ascending=False).index).head(top_n)
    cols = [
        "country",
        "cc_exclusion_rate_pct",
        "mnar_p_low_pct", "mnar_p_high_pct", "mnar_gap_low_minus_high_pct",
        "cc_p_low_pct", "cc_p_high_pct", "cc_gap_low_minus_high_pct",
        "gap_exaggeration_cc_minus_mnar_pct",
    ]
    optional = ["se_mnar_gap_low_minus_high_pct", "cc_se_gap_pct", "se_gap_change_approx_pct"]
    cols += [c for c in optional if c in table.columns]
    table[cols].to_csv(output_path, index=False)


# -----------------------------------------------------------------------------
# Main driver
# -----------------------------------------------------------------------------


def run_analysis(args: argparse.Namespace) -> None:
    torch.set_default_dtype(torch.double)

    data_path = Path(args.data)
    weight_path = Path(args.weights)
    result_dir = Path(args.result_dir)
    output_dir = Path(args.output_dir)
    figure_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    _, response_cols, raw_by_country = load_raw_by_country(data_path)
    weights_all = load_weights(weight_path)

    for var in [args.income_var, args.top_var]:
        if var not in response_cols:
            raise ValueError(f"Variable '{var}' is not among the first 20 response columns: {response_cols}")

    all_income_observed = torch.cat([
        raw[:, response_cols.index(args.income_var)] for raw in raw_by_country.values()
    ])
    default_low, default_high, inferred_scale = infer_default_income_thresholds(all_income_observed)
    low_threshold = default_low if args.low_threshold is None else args.low_threshold
    high_threshold = default_high if args.high_threshold is None else args.high_threshold

    if args.grouping == "fixed":
        print(
            f"Using fixed income thresholds: low <= {low_threshold}, high >= {high_threshold} "
            f"(inferred scale: {inferred_scale})."
        )
    else:
        print(
            f"Using country-specific weighted quantiles of the income-observed subsample: "
            f"low <= q{args.low_quantile}, high >= q{args.high_quantile}. "
            f"Cutpoints are fixed and applied identically to CC and MNAR-MI."
        )

    records: List[Dict[str, object]] = []
    for country_id, country_name in enumerate(COUNTRY_NAMES):
        raw_country = raw_by_country[country_id]
        weights_country = weights_for_country(weights_all, country_id)
        if raw_country.shape[0] != weights_country.numel():
            raise ValueError(
                f"Country {country_name}: raw n={raw_country.shape[0]} but weights n={weights_country.numel()}."
            )

        for fit_rep in args.fit_reps:
            loaded = load_result_pickle(result_dir, args.result_prefix, fit_rep, country_id)
            if loaded is None:
                if args.strict:
                    raise FileNotFoundError(result_dir / f"{args.result_prefix}{fit_rep}_{country_id}.pkl")
                continue
            responses_all, S_ij_all1, S_i_obs, D_hat_i_all, Lambda_hat = loaded
            if responses_all[0].shape[0] != raw_country.shape[0]:
                raise ValueError(
                    f"Country {country_name}, fit rep {fit_rep}: completed n={responses_all[0].shape[0]} "
                    f"but raw n={raw_country.shape[0]}."
                )

            res = self_interest_one_fit(
                raw_country=raw_country,
                responses_all=responses_all,
                response_cols=response_cols,
                weights=weights_country,
                income_var=args.income_var,
                top_var=args.top_var,
                grouping=args.grouping,
                low_threshold=low_threshold,
                high_threshold=high_threshold,
                low_quantile=args.low_quantile,
                high_quantile=args.high_quantile,
                top_threshold=args.top_threshold,
                S_ij_all1=None if args.no_rw_se else S_ij_all1,
                S_i_obs=None if args.no_rw_se else S_i_obs,
                D_hat_i_all=None if args.no_rw_se else D_hat_i_all,
                Lambda_hat=None if args.no_rw_se else Lambda_hat,
            )
            res.update(
                {
                    "country_id": country_id,
                    "country": country_name,
                    "fit_rep": fit_rep,
                    "income_var": args.income_var,
                    "top_var": args.top_var,
                    "top_threshold": args.top_threshold,
                    "low_threshold_arg": low_threshold,
                    "high_threshold_arg": high_threshold,
                    "low_quantile": args.low_quantile,
                    "high_quantile": args.high_quantile,
                    "income_scale_inferred": inferred_scale,
                }
            )
            records.append(res)

    if not records:
        raise RuntimeError("No self-interest records were computed. Check result file paths and fit reps.")

    rep_df = pd.DataFrame.from_records(records)
    rep_df.to_csv(output_dir / "self_interest_gradient_by_fit_rep.csv", index=False)

    agg_df = aggregate_fit_replications(rep_df, variance_method=args.variance_aggregation)

    # Carry non-numeric metadata that are constant within groups.
    meta_cols = ["top_threshold", "low_threshold_arg", "high_threshold_arg", "low_quantile", "high_quantile", "income_scale_inferred"]
    meta_df = rep_df.groupby(["country_id", "country", "income_var", "top_var", "grouping"], dropna=False)[meta_cols].first().reset_index()
    for col in meta_cols:
        if col in agg_df.columns:
            agg_df = agg_df.drop(columns=[col])
    agg_df = agg_df.merge(meta_df, on=["country_id", "country", "income_var", "top_var", "grouping"], how="left")

    agg_df = add_percentage_columns(agg_df)
    agg_df.to_csv(output_dir / "self_interest_gradient_long.csv", index=False)

    wide = agg_df.pivot_table(index=["country_id", "country"], values=[
        "mnar_p_low", "mnar_p_high", "mnar_gap_low_minus_high",
        "cc_p_low", "cc_p_high", "cc_gap_low_minus_high",
        "gap_exaggeration_cc_minus_mnar", "cc_exclusion_rate",
    ], aggfunc="first").reset_index()
    wide.to_csv(output_dir / "self_interest_gradient_wide.csv", index=False)

    save_top_table(agg_df, output_dir / f"top{args.top_n}_self_interest_gap_changes.csv", top_n=args.top_n)
    plot_low_high_mnar(agg_df, figure_dir / "self_interest_low_high_mnar.png")
    plot_gap_forest(agg_df, figure_dir / "self_interest_gap_forest_cc_vs_mnar.png")
    plot_cc_vs_mnar_gap(agg_df, figure_dir / "self_interest_cc_vs_mnar_gap_scatter.png")
    plot_gap_change(agg_df, figure_dir / "self_interest_gap_change_top_countries.png", top_n=max(args.top_n, 12))

    print("Saved self-interest gradient outputs to:", output_dir)
    print("Saved figures to:", figure_dir)
    print("Main CSV:", output_dir / "self_interest_gradient_long.csv")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Post-analysis self-interest gradient for ESS MNAR-MI result files."
    )
    parser.add_argument("--data", default="response_xcov_data.csv", help="Original response/covariate CSV.")
    parser.add_argument("--weights", default="post_weights.csv", help="Post-stratification weights CSV.")
    parser.add_argument("--result-dir", default="res_real_aic", help="Directory containing result pickle files.")
    parser.add_argument(
        "--result-prefix", default="K41_cntry_rep",
        help="Prefix before {fit_rep}_{country_id}.pkl, e.g. K41_cntry_rep."
    )
    parser.add_argument(
        "--fit-reps", nargs="+", type=int, default=[0, 1],
        help="Fit replications to read, e.g. --fit-reps 0 1. Use --fit-reps 0 if only rep0 exists."
    )
    parser.add_argument("--income-var", default="hinctnta", help="Household-income variable name.")
    parser.add_argument("--top-var", default="topinfr", help="G18/top-income unfairness variable name.")
    parser.add_argument("--top-threshold", type=float, default=0.45, help="Threshold for 1(topinfr > threshold).")
    parser.add_argument(
        "--grouping", choices=["fixed", "quantile"], default="quantile",
        help=(
            "Use country-specific weighted quantiles (default) of the complete-case "
            "subsample, or fixed external thresholds. In both modes the cutpoints "
            "are computed once and applied identically to CC and MNAR-MI estimates."
        ),
    )
    parser.add_argument(
        "--low-threshold", type=float, default=None,
        help="Fixed low-income threshold. Default is auto: 0.30 on 0-1 scale, 2 on 0-9 decile scale, or 3 on 1-10 decile scale."
    )
    parser.add_argument(
        "--high-threshold", type=float, default=None,
        help="Fixed high-income threshold. Default is auto: 0.70 on 0-1 scale, 7 on 0-9 decile scale, or 8 on 1-10 decile scale."
    )
    parser.add_argument("--low-quantile", type=float, default=0.25, help="Low-income weighted quantile cutoff.")
    parser.add_argument("--high-quantile", type=float, default=0.75, help="High-income weighted quantile cutoff.")
    parser.add_argument("--output-dir", default="results/self_interest_gradient", help="Output directory.")
    parser.add_argument(
        "--variance-aggregation", choices=["mean", "min", "max", "median"], default="mean",
        help="How to aggregate SEs across numerical fit replications."
    )
    parser.add_argument(
        "--no-rw-se", action="store_true",
        help="Skip Robins-Wang-style MNAR-MI standard-error calculations."
    )
    parser.add_argument("--strict", action="store_true", help="Fail if any requested result file is missing.")
    parser.add_argument("--top-n", type=int, default=8, help="Number of countries in top-change table.")
    return parser.parse_args(argv)


if __name__ == "__main__":
    run_analysis(parse_args())
