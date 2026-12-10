"""
Nonresponse-bias decomposition for the ESS Justice/Fairness application.

This post-analysis script uses the same fitted-result pickle files used by the
current real-data analysis scripts, e.g.

    res_real_aic/K41_cntry_rep0_0.pkl
    res_real_aic/K41_cntry_rep1_0.pkl

It does NOT refit the imputation model.  It reads

    response_xcov_data.csv
    post_weights.csv
    res_real_aic/K41_cntry_rep{fit_rep}_{country_id}.pkl

and produces country-level decompositions of complete-case distortion:

    mu_pop = (1-r) * mu_obs + r * mu_mis
    selection_contrast = mu_mis - mu_obs
    cc_distortion      = mu_pop - mu_obs

where mu_obs is the weighted estimate among item respondents, mu_mis is the
model-implied weighted estimate among item nonrespondents, mu_pop is the
MNAR-MI population estimate, and r is the weighted item-missingness rate.

Default focal variables:
    topinfr  = G18, top incomes judged unfairly high, 1(topinfr > 0.45)
    btminfr  = G19, bottom incomes judged unfairly low, 1(btminfr < 0.35)
    sofrdst  = equality norm, 1(sofrdst < 1.5)
    sofrwrk  = equity norm, 1(sofrwrk < 1.5)
    hinctnta = household income decile/score, identity transform

The binary cutoffs match the transformations used in the existing post-analysis
script (`post_analysis3 copy.py`).

Example:
    python nonresponse_decomposition_analysis.py \
        --data response_xcov_data.csv \
        --weights post_weights.csv \
        --result-dir res_real_aic \
        --result-prefix K41_cntry_rep \
        --fit-reps 0 1 \
        --output-dir results/nonresponse_decomp
"""

from __future__ import annotations

import argparse
import math
import pickle
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch


COUNTRY_NAMES: List[str] = [
    "AT",
    "BE",
    "BG",
    "CH",
    "CY",
    "CZ",
    "DE",
    "DK",
    "EE",
    "ES",
    "FI",
    "FR",
    "GB",
    "HR",
    "HU",
    "IE",
    "IS",
    "IT",
    "LT",
    "LV",
    "ME",
    "NL",
    "NO",
    "PL",
    "PT",
    "RS",
    "SE",
    "SI",
    "SK",
]


@dataclass(frozen=True)
class VariableSpec:
    name: str
    label: str
    short_label: str
    scale: str  # "proportion" or "continuous"
    transform: str
    threshold: Optional[float] = None
    direction: Optional[str] = None


def _as_double_tensor(x) -> torch.Tensor:
    """Convert common array-like objects to a CPU double tensor."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().double()
    return torch.as_tensor(x, dtype=torch.double)


def transform_values(y: torch.Tensor, spec: VariableSpec) -> torch.Tensor:
    """Apply the analysis transformation H_j(Y_j)."""
    y = _as_double_tensor(y)
    if spec.transform == "identity":
        return y.clone()
    if spec.transform == "lt":
        if spec.threshold is None:
            raise ValueError(f"No threshold supplied for {spec.name}")
        return (y < spec.threshold).double()
    if spec.transform == "gt":
        if spec.threshold is None:
            raise ValueError(f"No threshold supplied for {spec.name}")
        return (y > spec.threshold).double()
    raise ValueError(f"Unknown transform: {spec.transform}")


VARIABLE_SPECS: Dict[str, VariableSpec] = {
    # Current Q2 / G18-G19 variables.
    "topinfr": VariableSpec(
        name="topinfr",
        label="Top incomes judged unfairly high",
        short_label="G18 top unfairly high",
        scale="proportion",
        transform="gt",
        threshold=0.45,
        direction=">0.45",
    ),
    "btminfr": VariableSpec(
        name="btminfr",
        label="Bottom incomes judged unfairly low",
        short_label="G19 bottom unfairly low",
        scale="proportion",
        transform="lt",
        threshold=0.35,
        direction="<0.35",
    ),
    # Current Q1 variables.
    "sofrdst": VariableSpec(
        name="sofrdst",
        label="Supports equality norm",
        short_label="Equality norm",
        scale="proportion",
        transform="lt",
        threshold=1.5,
        direction="<1.5",
    ),
    "sofrwrk": VariableSpec(
        name="sofrwrk",
        label="Supports equity norm",
        short_label="Equity norm",
        scale="proportion",
        transform="lt",
        threshold=1.5,
        direction="<1.5",
    ),
    # Optional variables if desired.
    "sofrpr": VariableSpec(
        name="sofrpr",
        label="Supports need norm",
        short_label="Need norm",
        scale="proportion",
        transform="lt",
        threshold=1.5,
        direction="<1.5",
    ),
    "sofrprv": VariableSpec(
        name="sofrprv",
        label="Supports entitlement norm",
        short_label="Entitlement norm",
        scale="proportion",
        transform="lt",
        threshold=1.5,
        direction="<1.5",
    ),
    # Current Q3 / F41 variable.
    "hinctnta": VariableSpec(
        name="hinctnta",
        label="Household income decile/score",
        short_label="Household income",
        scale="continuous",
        transform="identity",
    ),
}


DEFAULT_VARIABLES: List[str] = ["topinfr", "btminfr", "sofrdst", "sofrwrk", "hinctnta"]
BINARY_HEATMAP_VARIABLES: List[str] = ["topinfr", "btminfr", "sofrdst", "sofrwrk"]


def weighted_mean(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Weighted mean with pre-filtered values and nonnegative weights."""
    denom = weights.sum()
    if denom <= 0:
        return torch.tensor(float("nan"), dtype=torch.double)
    return (values * weights).sum() / denom


def load_weights(path: Path) -> torch.Tensor:
    """Load post-stratification weights as a two-column double tensor."""
    weights_df = pd.read_csv(path)
    if weights_df.shape[1] < 2:
        raise ValueError("The weights file should have at least two columns: country id and weight.")
    return torch.as_tensor(weights_df.iloc[:, :2].values, dtype=torch.double)


def load_raw_by_country(data_path: Path) -> Tuple[pd.DataFrame, List[str], Dict[int, torch.Tensor]]:
    """Load original response/covariate data and split the first 20 response columns by country."""
    responses = pd.read_csv(data_path)
    if "cntry" not in responses.columns:
        raise ValueError("The data file must contain a 'cntry' column with integer country IDs 0,...,28.")

    # The fitting script uses values[:, :20] after dropping the country column.
    response_cols = list(responses.columns[1:21])
    if len(response_cols) != 20:
        raise ValueError(
            f"Expected 20 response columns after 'cntry', but found {len(response_cols)}."
        )

    raw_by_country: Dict[int, torch.Tensor] = {}
    for country_id in range(len(COUNTRY_NAMES)):
        subset = responses.loc[responses["cntry"] == country_id, response_cols]
        raw_by_country[country_id] = torch.as_tensor(subset.values, dtype=torch.double)
    return responses, response_cols, raw_by_country


def weights_for_country(weights: torch.Tensor, country_id: int) -> torch.Tensor:
    """Extract weights for a country, matching the existing scripts' convention."""
    w = weights[weights[:, 0] == country_id, 1].clone().double()
    if w.numel() == 0:
        raise ValueError(f"No weights found for country id {country_id}.")
    if torch.any(w < 0):
        raise ValueError(f"Negative weights found for country id {country_id}.")
    return w


def load_result_pickle(
    result_dir: Path, result_prefix: str, fit_rep: int, country_id: int
) -> Optional[Tuple[List[torch.Tensor], List[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Load the fitted-result pickle and return the pieces needed for post-analysis.

    The current result tuple starts with
        responses_all, S_ij_all1, S_i_obs, D_hat_i_all, Lambda_hat, ...
    in both `real_analysis_aic.py` and the current post-analysis scripts.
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
    """Robins-Wang style covariance matrix for estimating equations with tau^{-1}=I.

    This mirrors the algebra used in `mean_analysis_model` and `corr_analysis_model`,
    but allows a custom per-observation estimating function U_i(theta).
    The estimating functions supplied here are already scaled so that the derivative
    of the weighted estimating equation is -I.
    """
    if len(U_i_m_all) == 0:
        raise ValueError("No estimating-function copies were supplied.")

    copy_num = min(len(U_i_m_all), len(S_ij_all1))
    if copy_num < len(U_i_m_all) or copy_num < len(S_ij_all1):
        warnings.warn(
            "Number of imputed datasets and score copies differ. "
            f"Using the first {copy_num} copies."
        )
    U_i_m_all = U_i_m_all[:copy_num]
    S_ij_all1 = S_ij_all1[:copy_num]

    U_i_bar = sum(U_i_m_all) / copy_num  # n x q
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

    # Existing analysis code normalizes weights to sum 1 and then multiplies by
    # sum(w_i^2), giving the usual weighted effective-sample-size scaling.
    return Omega_hat


def decompose_one_variable_one_fit(
    raw_y: torch.Tensor,
    responses_all: List[torch.Tensor],
    response_col_idx: int,
    spec: VariableSpec,
    weights: torch.Tensor,
    S_ij_all1: Optional[List[torch.Tensor]] = None,
    S_i_obs: Optional[torch.Tensor] = None,
    D_hat_i_all: Optional[torch.Tensor] = None,
    Lambda_hat: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Compute decomposition estimates for one country, variable, and fit replication."""
    raw_y = _as_double_tensor(raw_y)
    weights = _as_double_tensor(weights)
    if raw_y.ndim != 1:
        raise ValueError("raw_y must be a one-dimensional tensor.")
    if weights.numel() != raw_y.numel():
        raise ValueError(
            f"Weights length {weights.numel()} does not match data length {raw_y.numel()}."
        )

    weights_norm = weights / weights.sum()
    R = ~torch.isnan(raw_y)
    R_d = R.double()
    M_d = (~R).double()
    p_obs = (weights_norm * R_d).sum()
    p_mis = (weights_norm * M_d).sum()
    missing_rate = p_mis

    if p_obs <= 0:
        raise ValueError(f"Variable {spec.name} has no observed values in this country.")

    h_raw = transform_values(raw_y, spec)
    h_raw = torch.where(R, h_raw, torch.full_like(h_raw, float("nan")))
    mu_obs = weighted_mean(h_raw[R], weights_norm[R])

    h_m_all: List[torch.Tensor] = []
    for completed in responses_all:
        y_m = _as_double_tensor(completed[:, response_col_idx])
        h_m = transform_values(y_m, spec)
        # Preserve the actually observed cells exactly for the respondent group.
        h_m = torch.where(R, torch.nan_to_num(h_raw, nan=0.0), h_m)
        h_m_all.append(h_m)

    h_bar = sum(h_m_all) / len(h_m_all)
    mu_pop = weighted_mean(h_bar, weights_norm)
    if p_mis > 0:
        mu_mis = weighted_mean(h_bar[~R], weights_norm[~R])
        selection_contrast = mu_mis - mu_obs
        cc_distortion = mu_pop - mu_obs
        cc_distortion_from_decomp = missing_rate * selection_contrast
    else:
        mu_mis = torch.tensor(float("nan"), dtype=torch.double)
        selection_contrast = torch.tensor(float("nan"), dtype=torch.double)
        cc_distortion = torch.tensor(0.0, dtype=torch.double)
        cc_distortion_from_decomp = torch.tensor(0.0, dtype=torch.double)

    out: Dict[str, float] = {
        "missing_rate": float(missing_rate),
        "mu_obs": float(mu_obs),
        "mu_mis": float(mu_mis),
        "mu_pop": float(mu_pop),
        "selection_contrast": float(selection_contrast),
        "cc_distortion": float(cc_distortion),
        "cc_distortion_from_decomp": float(cc_distortion_from_decomp),
        "abs_selection_contrast": float(torch.abs(selection_contrast)),
        "abs_cc_distortion": float(torch.abs(cc_distortion)),
        "n_obs_unweighted": int(R.sum().item()),
        "n_mis_unweighted": int((~R).sum().item()),
        "n_total_unweighted": int(R.numel()),
        "w_obs_sum_raw": float(weights[R].sum()),
        "w_mis_sum_raw": float(weights[~R].sum()),
        "w_total_sum_raw": float(weights.sum()),
        "n_imputations": len(h_m_all),
    }

    # Optional RW-style standard errors.  These are useful for tables/figures, but
    # the point estimates remain the primary output of this decomposition.
    if (
        p_mis > 0
        and S_ij_all1 is not None
        and S_i_obs is not None
        and D_hat_i_all is not None
        and Lambda_hat is not None
    ):
        U_i_m_all: List[torch.Tensor] = []
        for h_m in h_m_all:
            u_obs = R_d * (h_m - mu_obs) / p_obs
            u_mis = M_d * (h_m - mu_mis) / p_mis
            u_pop = h_m - mu_pop
            u_r = M_d - missing_rate
            U_i_m_all.append(torch.stack([u_obs, u_mis, u_pop, u_r], dim=1))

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

            grad_selection = torch.tensor([-1.0, 1.0, 0.0, 0.0], dtype=torch.double)
            grad_distortion = torch.tensor([-1.0, 0.0, 1.0, 0.0], dtype=torch.double)
            grad_decomp = torch.tensor(
                [
                    -float(missing_rate),
                    float(missing_rate),
                    0.0,
                    float(selection_contrast),
                ],
                dtype=torch.double,
            )

            def safe_se_var(var: torch.Tensor) -> float:
                val = float(var)
                if val < 0 and abs(val) < 1e-10:
                    val = 0.0
                return math.sqrt(val) if val >= 0 else float("nan")

            var_theta = torch.diag(cov_theta)
            out.update(
                {
                    "se_mu_obs": safe_se_var(var_theta[0]),
                    "se_mu_mis": safe_se_var(var_theta[1]),
                    "se_mu_pop": safe_se_var(var_theta[2]),
                    "se_missing_rate": safe_se_var(var_theta[3]),
                    "se_selection_contrast": safe_se_var(
                        grad_selection @ cov_theta @ grad_selection
                    ),
                    "se_cc_distortion": safe_se_var(
                        grad_distortion @ cov_theta @ grad_distortion
                    ),
                    "se_cc_distortion_from_decomp": safe_se_var(
                        grad_decomp @ cov_theta @ grad_decomp
                    ),
                }
            )
        except Exception as exc:  # pragma: no cover - server-side safeguard
            warnings.warn(f"Could not compute RW-style SE for {spec.name}: {exc}")

    return out


def aggregate_fit_replications(df: pd.DataFrame, variance_method: str = "mean") -> pd.DataFrame:
    """Aggregate results across fit replications, usually rep0 and rep1.

    The fit replications are repeated numerical fits on the same data, not bootstrap
    samples.  We therefore average point estimates across available fit reps and keep
    the across-replication Monte Carlo SD separately as `mc_sd_*`.
    """
    id_cols = ["country_id", "country", "variable", "label", "short_label", "scale", "transform"]
    numeric_cols = [c for c in df.columns if c not in id_cols + ["fit_rep"]]

    grouped = df.groupby(id_cols, dropna=False)
    mean_df = grouped[numeric_cols].mean().reset_index()
    mean_df["n_fit_reps"] = grouped["fit_rep"].nunique().values

    point_cols = [
        "mu_mis",
        "mu_pop",
        "selection_contrast",
        "cc_distortion",
        "cc_distortion_from_decomp",
    ]
    sd_df = grouped[point_cols].std(ddof=1).reset_index()
    sd_df = sd_df.rename(columns={c: f"mc_sd_{c}" for c in point_cols})
    mean_df = mean_df.merge(sd_df, on=id_cols, how="left")

    # Optionally aggregate SEs differently.  Existing scripts use the minimum across
    # two fit reps for some variances; `mean` is more conservative in most cases.
    se_cols = [c for c in df.columns if c.startswith("se_")]
    if se_cols and variance_method != "mean":
        if variance_method == "min":
            se_agg = grouped[se_cols].min().reset_index()
        elif variance_method == "max":
            se_agg = grouped[se_cols].max().reset_index()
        elif variance_method == "median":   # median SE across the fits
            se_agg = grouped[se_cols].median().reset_index()
        else:
            raise ValueError("variance_method must be one of: mean, min, max, median")
        # Drop mean SEs and replace with selected aggregation.
        mean_df = mean_df.drop(columns=[c for c in se_cols if c in mean_df.columns])
        mean_df = mean_df.merge(se_agg, on=id_cols, how="left")

    return mean_df


def add_percentage_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add percentage-point versions for proportion-scale rows."""
    df = df.copy()
    proportion_mask = df["scale"] == "proportion"
    cols_to_percent = [
        "missing_rate",
        "mu_obs",
        "mu_mis",
        "mu_pop",
        "selection_contrast",
        "cc_distortion",
        "cc_distortion_from_decomp",
        "abs_selection_contrast",
        "abs_cc_distortion",
        "se_mu_obs",
        "se_mu_mis",
        "se_mu_pop",
        "se_missing_rate",
        "se_selection_contrast",
        "se_cc_distortion",
        "se_cc_distortion_from_decomp",
        "mc_sd_mu_mis",
        "mc_sd_mu_pop",
        "mc_sd_selection_contrast",
        "mc_sd_cc_distortion",
        "mc_sd_cc_distortion_from_decomp",
    ]
    for col in cols_to_percent:
        if col in df.columns:
            new_col = f"{col}_pct"
            df[new_col] = np.where(proportion_mask, 100.0 * df[col], np.nan)
    return df


def plot_selection_heatmap(df: pd.DataFrame, output_path: Path) -> None:
    """Heatmap of respondent/nonrespondent selection contrasts for binary variables."""
    plot_df = df[df["variable"].isin(BINARY_HEATMAP_VARIABLES)].copy()
    if plot_df.empty:
        return

    g18 = plot_df[plot_df["variable"] == "topinfr"][["country", "cc_distortion", "missing_rate"]].copy()
    g18 = g18.sort_values("cc_distortion", ascending=False)
    ordered_countries = g18["country"].tolist()
    ordered_countries += [c for c in COUNTRY_NAMES if c not in ordered_countries]

    g18_missing = (
        plot_df[plot_df["variable"] == "topinfr"]
        .set_index("country")["missing_rate"]
        .reindex(ordered_countries)
        * 100.0
    )
    y_tick_labels = [f"{c}  ({m:.1f}%)" if np.isfinite(m) else c for c, m in zip(ordered_countries, g18_missing)]

    col_order = [v for v in BINARY_HEATMAP_VARIABLES if v in plot_df["variable"].unique()]
    labels = [VARIABLE_SPECS[v].short_label for v in col_order]
    matrix = (
        plot_df.pivot(index="country", columns="variable", values="selection_contrast")
        .reindex(index=ordered_countries, columns=col_order)
        .to_numpy()
        * 100.0
    )

    vmax = float(np.nanmax(np.abs(matrix)))
    if not np.isfinite(vmax) or vmax == 0:
        vmax = 1.0
    fig, ax = plt.subplots(figsize=(5.0, 8.0))
    im = ax.imshow(matrix, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(len(col_order)))
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(len(ordered_countries)))
    ax.set_yticklabels(y_tick_labels, fontsize=8)
    ax.tick_params(axis="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("Model-implied difference between item nonrespondents and respondents", fontsize=9, pad=8)

    threshold = 0.6 * vmax
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            if not np.isfinite(val):
                continue
            color = "white" if abs(val) > threshold else "black"
            ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=6.5, color=color)

    cbar = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.02)
    cbar.set_label("pp", fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_selection_contrast_forest(
    df: pd.DataFrame, variable: str, output_path: Path, orientation: str = "horizontal"
) -> None:
    """Forest plot of per-country selection contrast with 95% CIs for one variable.

    orientation="horizontal" lays the figure down (countries on the x-axis); "vertical"
    stacks countries on the y-axis.
    """
    plot_df = df[df["variable"] == variable].copy()
    if plot_df.empty:
        return
    plot_df = plot_df.sort_values("selection_contrast", ascending=True).reset_index(drop=True)

    contrast = 100.0 * plot_df["selection_contrast"].to_numpy()
    if "se_selection_contrast" in plot_df.columns:
        se = 100.0 * plot_df["se_selection_contrast"].to_numpy()
    else:
        se = np.full_like(contrast, np.nan)
    miss_pct = 100.0 * plot_df["missing_rate"].to_numpy()
    tick_labels = [f"{c}  ({m:.1f}%)" for c, m in zip(plot_df["country"], miss_pct)]
    idx = np.arange(len(plot_df))
    short = VARIABLE_SPECS[variable].short_label
    title = f"Model-implied difference between item nonrespondents and respondents:\n{short}"

    if orientation == "horizontal":
        fig, ax = plt.subplots(figsize=(7.5, 3.4))
        ax.axhline(0, color="grey", linewidth=0.8, linestyle="--")
        ax.errorbar(
            idx, contrast, yerr=1.96 * se,
            fmt="o", color="black", ecolor="black",
            markersize=3.0, elinewidth=0.7, capsize=2,
        )
        ax.set_xticks(idx)
        ax.set_xticklabels(tick_labels, rotation=60, ha="right", fontsize=7)
        ax.set_ylabel("Nonrespondents minus respondents (pp)", fontsize=9)
    elif orientation == "vertical":
        fig, ax = plt.subplots(figsize=(4.5, 7.5))
        ax.axvline(0, color="grey", linewidth=0.8, linestyle="--")
        ax.errorbar(
            contrast, idx, xerr=1.96 * se,
            fmt="o", color="black", ecolor="black",
            markersize=3.5, elinewidth=0.8, capsize=2,
        )
        ax.set_yticks(idx)
        ax.set_yticklabels(tick_labels, fontsize=8)
        ax.set_xlabel("Nonrespondents minus respondents (pp)", fontsize=9)
    else:
        raise ValueError("orientation must be 'horizontal' or 'vertical'.")

    ax.tick_params(axis="both", labelsize=8, length=0)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.set_title(title, fontsize=9, pad=8)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_missingness_vs_selection(df: pd.DataFrame, variable: str, output_path: Path) -> None:
    """Scatterplot: missingness rate versus selection contrast."""
    plot_df = df[df["variable"] == variable].copy()
    if plot_df.empty:
        return
    spec = VARIABLE_SPECS[variable]
    x = plot_df["missing_rate"].to_numpy() * (100.0 if spec.scale == "proportion" else 1.0)
    y = plot_df["selection_contrast"].to_numpy() * (100.0 if spec.scale == "proportion" else 1.0)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(x, y)
    ax.axhline(0, linewidth=1)
    ax.set_xlabel("Weighted item-missingness rate (%)")
    ylabel = "Selection contrast"
    if spec.scale == "proportion":
        ylabel += " (percentage points)"
    ax.set_ylabel(ylabel)
    ax.set_title(f"Missingness amount versus selection: {spec.short_label}")

    # Label the largest complete-case distortions.
    top_label = plot_df.reindex(plot_df["abs_cc_distortion"].sort_values(ascending=False).index).head(8)
    for _, row in top_label.iterrows():
        ax.annotate(row["country"], (row["missing_rate"] * 100.0, row["selection_contrast"] * 100.0))

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_arrow_cc_to_pop(df: pd.DataFrame, variable: str, output_path: Path) -> None:
    """Arrow/line plot from respondent-only complete-case estimate to MNAR-MI population estimate."""
    plot_df = df[df["variable"] == variable].copy()
    if plot_df.empty:
        return
    spec = VARIABLE_SPECS[variable]
    plot_df = plot_df.sort_values("mu_pop", ascending=True).reset_index(drop=True)
    factor = 100.0 if spec.scale == "proportion" else 1.0

    fig, ax = plt.subplots(figsize=(9, 10))
    for row_idx, row in plot_df.iterrows():
        x0 = row["mu_obs"] * factor
        x1 = row["mu_pop"] * factor
        ax.plot([x0, x1], [row_idx, row_idx], marker="o")
        ax.annotate("", xy=(x1, row_idx), xytext=(x0, row_idx), arrowprops={"arrowstyle": "->"})

    ax.set_yticks(range(plot_df.shape[0]))
    ax.set_yticklabels(plot_df["country"].tolist())
    xlabel = "Estimate"
    if spec.scale == "proportion":
        xlabel += " (%)"
    ax.set_xlabel(xlabel)
    ax.set_title(f"Complete-case estimate to MNAR-MI population estimate: {spec.short_label}")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def save_top_distortion_table(df: pd.DataFrame, variable: str, output_path: Path, top_n: int = 8) -> None:
    """Save a compact table sorted by absolute complete-case distortion."""
    spec = VARIABLE_SPECS[variable]
    var_df = df[df["variable"] == variable].copy()
    if var_df.empty:
        return
    var_df = var_df.sort_values("abs_cc_distortion", ascending=False).head(top_n)
    cols = [
        "country",
        "missing_rate",
        "mu_obs",
        "mu_mis",
        "mu_pop",
        "selection_contrast",
        "cc_distortion",
    ]
    se_cols = ["se_selection_contrast", "se_cc_distortion"]
    cols += [c for c in se_cols if c in var_df.columns]
    out = var_df[cols].copy()
    if spec.scale == "proportion":
        for col in cols:
            if col != "country":
                out[col] = 100.0 * out[col]
        out = out.rename(
            columns={
                "missing_rate": "missing_rate_pct",
                "mu_obs": "mu_obs_pct",
                "mu_mis": "mu_mis_pct",
                "mu_pop": "mu_pop_pct",
                "selection_contrast": "selection_contrast_pctpt",
                "cc_distortion": "cc_distortion_pctpt",
                "se_selection_contrast": "se_selection_contrast_pctpt",
                "se_cc_distortion": "se_cc_distortion_pctpt",
            }
        )
    out.to_csv(output_path, index=False)


def bivariate_response_pattern_one_fit(
    raw_country: torch.Tensor,
    responses_all: List[torch.Tensor],
    response_cols: List[str],
    weights: torch.Tensor,
    income_var: str = "hinctnta",
    top_var: str = "topinfr",
) -> pd.DataFrame:
    """Estimate income/top-fairness summaries by the four observed/missing patterns.

    This is a bridge to the self-interest analysis: complete-case correlation uses only
    pattern (income observed, top fairness observed).  The other three groups show who
    is excluded.
    """
    income_idx = response_cols.index(income_var)
    top_idx = response_cols.index(top_var)
    income_raw = raw_country[:, income_idx]
    top_raw = raw_country[:, top_idx]
    R_income = ~torch.isnan(income_raw)
    R_top = ~torch.isnan(top_raw)

    w = _as_double_tensor(weights)
    w_norm = w / w.sum()

    income_spec = VARIABLE_SPECS[income_var]
    top_spec = VARIABLE_SPECS[top_var]

    income_all = []
    top_all = []
    for completed in responses_all:
        income_m = transform_values(completed[:, income_idx], income_spec)
        top_m = transform_values(completed[:, top_idx], top_spec)
        income_obs = transform_values(income_raw, income_spec)
        top_obs = transform_values(top_raw, top_spec)
        income_m = torch.where(R_income, torch.nan_to_num(income_obs, nan=0.0), income_m)
        top_m = torch.where(R_top, torch.nan_to_num(top_obs, nan=0.0), top_m)
        income_all.append(income_m)
        top_all.append(top_m)
    income_bar = sum(income_all) / len(income_all)
    top_bar = sum(top_all) / len(top_all)

    records = []
    pattern_defs = [
        (1, 1, R_income & R_top, "income observed, G18 observed"),
        (1, 0, R_income & (~R_top), "income observed, G18 missing"),
        (0, 1, (~R_income) & R_top, "income missing, G18 observed"),
        (0, 0, (~R_income) & (~R_top), "income missing, G18 missing"),
    ]
    for ri, rt, mask, desc in pattern_defs:
        if mask.sum() == 0:
            share = 0.0
            income_mean = float("nan")
            top_mean = float("nan")
            n = 0
        else:
            share = float(w_norm[mask].sum())
            income_mean = float(weighted_mean(income_bar[mask], w_norm[mask]))
            top_mean = float(weighted_mean(top_bar[mask], w_norm[mask]))
            n = int(mask.sum().item())
        records.append(
            {
                "R_income": ri,
                "R_topinfr": rt,
                "pattern": f"{ri}{rt}",
                "pattern_description": desc,
                "pattern_share": share,
                "income_mean": income_mean,
                "top_unfair_high": top_mean,
                "n_unweighted": n,
            }
        )
    return pd.DataFrame.from_records(records)


def aggregate_bivariate_patterns(df: pd.DataFrame) -> pd.DataFrame:
    id_cols = [
        "country_id",
        "country",
        "R_income",
        "R_topinfr",
        "pattern",
        "pattern_description",
    ]
    numeric_cols = [c for c in df.columns if c not in id_cols + ["fit_rep"]]
    out = df.groupby(id_cols, dropna=False)[numeric_cols].mean().reset_index()
    out["top_unfair_high_pct"] = 100.0 * out["top_unfair_high"]
    out["pattern_share_pct"] = 100.0 * out["pattern_share"]
    return out


def plot_bivariate_patterns(df: pd.DataFrame, output_path: Path, top_n_countries: int = 6) -> None:
    """Plot G18 top unfairness by four response patterns for countries with largest excluded share."""
    if df.empty:
        return
    cc_share = df[df["pattern"] == "11"][["country", "pattern_share"]].copy()
    cc_share["excluded_share"] = 1.0 - cc_share["pattern_share"]
    countries = cc_share.sort_values("excluded_share", ascending=False).head(top_n_countries)["country"].tolist()
    plot_df = df[df["country"].isin(countries)].copy()
    plot_df["x_label"] = plot_df["country"] + "\n" + plot_df["pattern"]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(np.arange(plot_df.shape[0]), plot_df["top_unfair_high_pct"].to_numpy())
    ax.set_xticks(np.arange(plot_df.shape[0]))
    ax.set_xticklabels(plot_df["x_label"].tolist(), rotation=45, ha="right")
    ax.set_ylabel("Estimated G18 top-unfairly-high proportion (%)")
    ax.set_title("Top-income unfairness by income/G18 response pattern")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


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

    variables = args.variables
    for var in variables:
        if var not in VARIABLE_SPECS:
            raise ValueError(f"Unknown variable '{var}'. Known variables: {sorted(VARIABLE_SPECS)}")
        if var not in response_cols:
            raise ValueError(f"Variable '{var}' is not among the first 20 response columns.")

    records: List[Dict[str, object]] = []
    bivar_records: List[pd.DataFrame] = []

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
                    raise FileNotFoundError(
                        result_dir / f"{args.result_prefix}{fit_rep}_{country_id}.pkl"
                    )
                continue
            responses_all, S_ij_all1, S_i_obs, D_hat_i_all, Lambda_hat = loaded
            if responses_all[0].shape[0] != raw_country.shape[0]:
                raise ValueError(
                    f"Country {country_name}, fit rep {fit_rep}: completed n={responses_all[0].shape[0]} "
                    f"but raw n={raw_country.shape[0]}."
                )

            for var in variables:
                spec = VARIABLE_SPECS[var]
                col_idx = response_cols.index(var)
                result = decompose_one_variable_one_fit(
                    raw_y=raw_country[:, col_idx],
                    responses_all=responses_all,
                    response_col_idx=col_idx,
                    spec=spec,
                    weights=weights_country,
                    S_ij_all1=None if args.no_rw_se else S_ij_all1,
                    S_i_obs=None if args.no_rw_se else S_i_obs,
                    D_hat_i_all=None if args.no_rw_se else D_hat_i_all,
                    Lambda_hat=None if args.no_rw_se else Lambda_hat,
                )
                result.update(
                    {
                        "country_id": country_id,
                        "country": country_name,
                        "fit_rep": fit_rep,
                        "variable": var,
                        "label": spec.label,
                        "short_label": spec.short_label,
                        "scale": spec.scale,
                        "transform": spec.direction or spec.transform,
                    }
                )
                records.append(result)

            if args.include_bivariate_patterns:
                bivar = bivariate_response_pattern_one_fit(
                    raw_country=raw_country,
                    responses_all=responses_all,
                    response_cols=response_cols,
                    weights=weights_country,
                    income_var=args.bivariate_income_var,
                    top_var=args.bivariate_top_var,
                )
                bivar["country_id"] = country_id
                bivar["country"] = country_name
                bivar["fit_rep"] = fit_rep
                bivar_records.append(bivar)

    if not records:
        raise RuntimeError("No decomposition records were computed. Check result file paths and fit reps.")

    rep_df = pd.DataFrame.from_records(records)
    rep_df.to_csv(output_dir / "nonresponse_decomposition_by_fit_rep.csv", index=False)

    agg_df = aggregate_fit_replications(rep_df, variance_method=args.variance_aggregation)
    agg_df = add_percentage_columns(agg_df)
    agg_df.to_csv(output_dir / "nonresponse_decomposition_long.csv", index=False)

    # A wide table can be convenient for quickly drafting text/tables.
    wide_cols = ["mu_obs", "mu_mis", "mu_pop", "selection_contrast", "cc_distortion", "missing_rate"]
    wide_df = agg_df.pivot_table(
        index=["country_id", "country"],
        columns="variable",
        values=wide_cols,
        aggfunc="first",
    )
    wide_df.columns = [f"{stat}_{var}" for stat, var in wide_df.columns]
    wide_df = wide_df.reset_index()
    wide_df.to_csv(output_dir / "nonresponse_decomposition_wide.csv", index=False)

    # Main manuscript-style outputs for the first analysis.
    plot_selection_heatmap(agg_df, figure_dir / "selection_contrast_heatmap.png")
    plot_selection_contrast_forest(agg_df, "topinfr", figure_dir / "g18_selection_contrast_forest.png")
    plot_missingness_vs_selection(agg_df, "topinfr", figure_dir / "g18_missingness_vs_selection.png")
    plot_arrow_cc_to_pop(agg_df, "topinfr", figure_dir / "g18_cc_to_mnar_arrow.png")
    save_top_distortion_table(
        agg_df,
        "topinfr",
        output_dir / f"top{args.top_n}_g18_complete_case_distortions.csv",
        top_n=args.top_n,
    )

    # Optional F41 table: same decomposition on the income scale.
    if "hinctnta" in variables:
        save_top_distortion_table(
            agg_df,
            "hinctnta",
            output_dir / f"top{args.top_n}_hinctnta_complete_case_distortions.csv",
            top_n=args.top_n,
        )

    if bivar_records:
        bivar_rep_df = pd.concat(bivar_records, ignore_index=True)
        bivar_rep_df.to_csv(output_dir / "bivariate_income_g18_patterns_by_fit_rep.csv", index=False)
        bivar_agg_df = aggregate_bivariate_patterns(bivar_rep_df)
        bivar_agg_df.to_csv(output_dir / "bivariate_income_g18_patterns.csv", index=False)
        plot_bivariate_patterns(
            bivar_agg_df,
            figure_dir / "bivariate_income_g18_patterns_top_countries.png",
            top_n_countries=args.bivariate_plot_countries,
        )

    print("Saved decomposition outputs to:", output_dir)
    print("Saved figures to:", figure_dir)
    print("Main CSV:", output_dir / "nonresponse_decomposition_long.csv")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Post-analysis nonresponse decomposition for ESS MNAR-MI result files."
    )
    parser.add_argument("--data", default="response_xcov_data.csv", help="Original response/covariate CSV.")
    parser.add_argument("--weights", default="post_weights.csv", help="Post-stratification weights CSV.")
    parser.add_argument("--result-dir", default="res_real_aic", help="Directory containing result pickle files.")
    parser.add_argument(
        "--result-prefix",
        default="K41_cntry_rep",
        help="Prefix before {fit_rep}_{country_id}.pkl, e.g. K41_cntry_rep.",
    )
    parser.add_argument(
        "--fit-reps",
        nargs="+",
        type=int,
        default=[0, 1],
        help="Fit replications to read, e.g. --fit-reps 0 1. Use --fit-reps 0 if only rep0 exists.",
    )
    parser.add_argument(
        "--variables",
        nargs="+",
        default=DEFAULT_VARIABLES,
        help=f"Variables to decompose. Default: {' '.join(DEFAULT_VARIABLES)}.",
    )
    parser.add_argument(
        "--output-dir",
        default="results/nonresponse_decomp",
        help="Directory for CSV tables and figures.",
    )
    parser.add_argument(
        "--variance-aggregation",
        choices=["mean", "min", "max", "median"],
        default="mean",
        help="How to aggregate RW-style SEs across numerical fit replications.",
    )
    parser.add_argument(
        "--no-rw-se",
        action="store_true",
        help="Skip Robins-Wang-style standard-error calculations and compute point estimates only.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail if any requested result file is missing; otherwise skip missing result files with warnings.",
    )
    parser.add_argument("--top-n", type=int, default=8, help="Number of countries in top-distortion tables.")
    parser.add_argument(
        "--include-bivariate-patterns",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also compute income/G18 four-pattern summaries for the current Q3 setting.",
    )
    parser.add_argument("--bivariate-income-var", default="hinctnta")
    parser.add_argument("--bivariate-top-var", default="topinfr")
    parser.add_argument(
        "--bivariate-plot-countries",
        type=int,
        default=6,
        help="Number of high-exclusion countries shown in the bivariate-pattern figure.",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    run_analysis(parse_args())
