"""Nonresponse-bias decomposition using per-country AIC-min-among-admissible dims.

Wraps ../nonresponse_decomposition_analysis.py with a monkey-patched
load_result_pickle so it consumes admissible_aic/res/{country}_K{k1}_{k2}_rep{r}.pkl
instead of the fixed K41 naming.

Outputs (mirrors the original layout) go to:
    admissible_aic/nonresponse_decomp_results/
        nonresponse_decomposition_long.csv
        nonresponse_decomposition_wide.csv
        nonresponse_decomposition_by_fit_rep.csv
        top8_g18_complete_case_distortions.csv
        top8_hinctnta_complete_case_distortions.csv
        bivariate_income_g18_patterns.csv
        bivariate_income_g18_patterns_by_fit_rep.csv
        figures/selection_contrast_heatmap.png
        figures/selection_contrast_heatmap_nomiss.png
        figures/selection_contrast_heatmap_horizontal.png
        figures/g18_selection_contrast_forest.png
        figures/g18_missingness_vs_selection.png
        figures/g18_cc_to_mnar_arrow.png
        figures/bivariate_income_g18_patterns_top_countries.png

Run from real_data/admissible_aic/:
    python3.11 nonresponse_decomp_admissible.py             # uses --fit-reps 0 1 by default
    python3.11 nonresponse_decomp_admissible.py 0 1 2 3 4   # use all 5 reps where available
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import warnings
from pathlib import Path
from typing import List, Optional, Tuple

import torch

# Make the parent script importable
sys.path.insert(0, "..")
sys.path.insert(0, "../..")
import nonresponse_decomposition_analysis as nda  # noqa: E402
from _per_country_dims import COUNTRY_NAMES, country_dims  # noqa: E402


# ---- Build the country_id -> (country_code, K1, K2) lookup once ----
COUNTRY_DIMS = {ci: country_dims(ci) for ci in range(len(COUNTRY_NAMES))}


def load_result_pickle_admissible(
    result_dir: Path, result_prefix: str, fit_rep: int, country_id: int,
) -> Optional[Tuple[List[torch.Tensor], List[torch.Tensor],
                    torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Drop-in replacement for nda.load_result_pickle.

    Uses the admissible_aic naming pattern
        {country}_K{k1}_{k2}_rep{fit_rep}.pkl
    instead of {prefix}{fit_rep}_{country_id}.pkl.
    """
    country = COUNTRY_NAMES[country_id]
    k1, k2  = COUNTRY_DIMS[country_id]
    file_path = result_dir / f"{country}_K{k1}_{k2}_rep{fit_rep}.pkl"
    if not file_path.exists():
        warnings.warn(f"Missing result file: {file_path}")
        return None
    with file_path.open("rb") as f:
        result = pickle.load(f)
    if len(result) < 5:
        raise ValueError(f"Unexpected pickle structure in {file_path}; length={len(result)}")
    responses_all = [nda._as_double_tensor(x) for x in result[0]]
    S_ij_all1     = [nda._as_double_tensor(x) for x in result[1]]
    S_i_obs       = nda._as_double_tensor(result[2])
    D_hat_i_all   = nda._as_double_tensor(result[3])
    Lambda_hat    = nda._as_double_tensor(result[4])
    return responses_all, S_ij_all1, S_i_obs, D_hat_i_all, Lambda_hat


def main():
    # Allow passing rep indices on the CLI; default to [0, 1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fit_reps", nargs="*", type=int, default=[0, 1],
                   help="Fit-rep indices to include (default: 0 1)")
    args_local = p.parse_args()

    # Build the argparse.Namespace the wrapped script expects
    args = nda.parse_args([
        "--data",          "../response_xcov_data.csv",
        "--weights",       "../post_weights.csv",
        "--result-dir",    "res",
        "--result-prefix", "IGNORED_admissible",   # ignored by patched loader
        "--fit-reps",      *map(str, args_local.fit_reps),
        "--output-dir",    "nonresponse_decomp_results",
        # SE_AGG=median (default) -> median SE across fits; SE_AGG=R1 -> mean SE (an earlier rule)
        "--variance-aggregation",
        {"median": "median", "R1": "mean"}[os.environ.get("SE_AGG", "median")],
        "--include-bivariate-patterns",
    ])

    # Apply the monkey-patch
    nda.load_result_pickle = load_result_pickle_admissible

    print(f"Running with fit_reps = {args_local.fit_reps}")
    nda.run_analysis(args)

    # Also regenerate the two extra heatmap variants (no missingness column,
    # plus a horizontal layout) that the manuscript uses.
    import regen_selection_contrast_heatmap as regen  # noqa: E402
    base = Path("nonresponse_decomp_results")
    csv_path = base / "nonresponse_decomposition_long.csv"
    regen.plot_vertical(csv_path, base / "figures" / "selection_contrast_heatmap_nomiss.png")
    regen.plot_horizontal(csv_path, base / "figures" / "selection_contrast_heatmap_horizontal.png")


if __name__ == "__main__":
    main()
