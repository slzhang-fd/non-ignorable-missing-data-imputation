"""Collect Study II ML-comparator simulation results."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
REVISION_DIR = THIS_DIR.parent
sys.path.insert(0, str(REVISION_DIR))

from common.eval_utils import load_pickle_results, summarize_method_results, summarize_per_variable  # noqa: E402
from common.sim_params import STUDY2_DIMS  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--res-root", default=str(THIS_DIR / "res2_ml"))
    parser.add_argument("--out", default=str(THIS_DIR / "summary_simu2_ml"))
    parser.add_argument("--use-sample-truth", action="store_true", help="Use each replication's complete-data sample mean instead of population truth.")
    args = parser.parse_args()

    res_root = Path(args.res_root)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    methods = ["prop_ign", "prop_nonign", "missforest", "rfmice"]

    grouped_tables = []
    variable_tables = []
    for method_dir in methods:
        paths = sorted((res_root / method_dir).glob("res_*.pkl"))
        if not paths:
            print(f"No results found for {method_dir}: {res_root / method_dir}")
            continue
        results = load_pickle_results(paths)
        grouped_tables.append(
            summarize_method_results(
                results, n_cont=STUDY2_DIMS.n_cont,
                use_population_truth=not args.use_sample_truth,
            )
        )
        variable_tables.append(
            summarize_per_variable(
                results, n_cont=STUDY2_DIMS.n_cont,
                use_population_truth=not args.use_sample_truth,
            )
        )

    grouped = pd.concat(grouped_tables, ignore_index=True)
    per_variable = pd.concat(variable_tables, ignore_index=True)
    grouped.to_csv(out_dir / "grouped_summary.csv", index=False)
    per_variable.to_csv(out_dir / "per_variable_summary.csv", index=False)
    print(grouped)
    print(f"Saved summaries to {out_dir}")


if __name__ == "__main__":
    main()
