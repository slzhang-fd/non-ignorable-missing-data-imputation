"""Self-interest gradient analysis using per-country AIC-min-among-admissible dims.

Wraps ../self_interest_gradient_analysis.py with a monkey-patched
load_result_pickle so it consumes
    res/{country}_K{k1}_{k2}_rep{r}.pkl
instead of the fixed-K41 naming.

Defaults match the existing manuscript run that produced
    results/self_interest_gradient_low02_high07/figures/self_interest_gap_forest_cc_vs_mnar.png
with the income groups of the paper: low income = F41 categories 0-2, high income = F41 categories 7-9
(the three lowest and the three highest national income deciles).

Outputs:
    admissible_aic/self_interest_gradient_low02_high07/
        self_interest_gradient_long.csv
        self_interest_gradient_wide.csv
        self_interest_gradient_by_fit_rep.csv
        top8_self_interest_gap_changes.csv
        figures/self_interest_gap_forest_cc_vs_mnar.png   <-- main target
        figures/self_interest_low_high_mnar.png
        figures/self_interest_cc_vs_mnar_gap_scatter.png
        figures/self_interest_gap_change_top_countries.png

Run from real_data/admissible_aic/:
    python3.11 self_interest_admissible.py             # default reps 0 1
    python3.11 self_interest_admissible.py 0 1 2 3 4   # use all available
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

sys.path.insert(0, "..")
sys.path.insert(0, "../..")
import self_interest_gradient_analysis as sia  # noqa: E402
from _per_country_dims import COUNTRY_NAMES, country_dims  # noqa: E402


COUNTRY_DIMS = {ci: country_dims(ci) for ci in range(len(COUNTRY_NAMES))}


def load_result_pickle_admissible(
    result_dir: Path, result_prefix: str, fit_rep: int, country_id: int,
) -> Optional[Tuple[List[torch.Tensor], List[torch.Tensor],
                    torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Drop-in replacement for sia.load_result_pickle: uses the admissible_aic
    filename pattern {country}_K{k1}_{k2}_rep{fit_rep}.pkl."""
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
    responses_all = [sia._as_double_tensor(x) for x in result[0]]
    S_ij_all1     = [sia._as_double_tensor(x) for x in result[1]]
    S_i_obs       = sia._as_double_tensor(result[2])
    D_hat_i_all   = sia._as_double_tensor(result[3])
    Lambda_hat    = sia._as_double_tensor(result[4])
    return responses_all, S_ij_all1, S_i_obs, D_hat_i_all, Lambda_hat


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fit_reps", nargs="*", type=int, default=[0, 1],
                   help="Fit-rep indices to include (default: 0 1)")
    args_local = p.parse_args()

    args = sia.parse_args([
        "--data",          "../response_xcov_data.csv",
        "--weights",       "../post_weights.csv",
        "--result-dir",    "res",
        "--result-prefix", "IGNORED_admissible",   # ignored by patched loader
        "--fit-reps",      *map(str, args_local.fit_reps),
        # F41 is stored as 0, 0.1, ..., 0.9 (national income deciles). Low income = categories 0-2 and
        # high income = categories 7-9. The thresholds are the midpoints between categories, so that an
        # imputed value is assigned to the nearest category, as for G18 (threshold 0.45).
        "--grouping",       "fixed",
        "--low-threshold",  "0.25",
        "--high-threshold", "0.65",
        "--output-dir",    "self_interest_gradient_low02_high07",
        # SE_AGG=median (default) -> median SE across fits; SE_AGG=R1 -> mean SE (an earlier rule)
        "--variance-aggregation",
        {"median": "median", "R1": "mean"}[os.environ.get("SE_AGG", "median")],
    ])

    sia.load_result_pickle = load_result_pickle_admissible

    print(f"Running with fit_reps = {args_local.fit_reps}  (low income: F41 0-2, high income: F41 7-9)")
    sia.run_analysis(args)


if __name__ == "__main__":
    main()
