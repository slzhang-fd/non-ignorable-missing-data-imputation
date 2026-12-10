"""Collect direct-covariate-effect sensitivity simulation results."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
REVISION_DIR = THIS_DIR.parent
sys.path.insert(0, str(REVISION_DIR))

from common.eval_utils import load_pickle_results, summarize_method_results, summarize_per_variable  # noqa: E402
from common.sim_params import DIRECT_COV_DIMS  # noqa: E402


def _strength_label(delta: float) -> str:
    return f"delta_{delta:.3f}".replace(".", "p").replace("-", "m")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--res-root", default=str(THIS_DIR / "res_cov"))
    parser.add_argument("--out", default=str(THIS_DIR / "summary_cov"))
    parser.add_argument("--strengths", nargs="+", type=float, default=[0.0, 0.3, 0.6])
    parser.add_argument("--use-sample-truth", action="store_true")
    args = parser.parse_args()

    res_root = Path(args.res_root)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    method_dirs = ["restricted", "full"]

    grouped_tables = []
    variable_tables = []
    for delta in args.strengths:
        label = _strength_label(delta)
        for method_dir in method_dirs:
            paths = sorted((res_root / label / method_dir).glob("res_*.pkl"))
            if not paths:
                print(f"No results found: delta={delta}, method={method_dir}")
                continue
            results = load_pickle_results(paths)
            grouped = summarize_method_results(
                results,
                n_cont=DIRECT_COV_DIMS.n_cont,
                use_population_truth=not args.use_sample_truth,
            )
            grouped.insert(0, "direct_strength", delta)
            per_var = summarize_per_variable(
                results,
                n_cont=DIRECT_COV_DIMS.n_cont,
                use_population_truth=not args.use_sample_truth,
            )
            per_var.insert(0, "direct_strength", delta)
            grouped_tables.append(grouped)
            variable_tables.append(per_var)

    grouped_all = pd.concat(grouped_tables, ignore_index=True)
    per_variable_all = pd.concat(variable_tables, ignore_index=True)
    grouped_all.to_csv(out_dir / "grouped_summary.csv", index=False)
    per_variable_all.to_csv(out_dir / "per_variable_summary.csv", index=False)
    print(grouped_all)
    print(f"Saved summaries to {out_dir}")


if __name__ == "__main__":
    main()
