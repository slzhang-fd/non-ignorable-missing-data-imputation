"""Study II data generation for the ML-comparator revision analysis.

This replaces the in-script data generation in simu2_1.py/simu2_2.py so that
all methods are compared on the same replication.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import torch

THIS_DIR = Path(__file__).resolve().parent
REVISION_DIR = THIS_DIR.parent
PROJECT_ROOT = Path(os.getenv("PROJECT_ROOT", THIS_DIR.parents[1]))
sys.path.insert(0, str(REVISION_DIR))
sys.path.insert(0, str(PROJECT_ROOT))

from common.run_utils import get_rep, save_pickle  # noqa: E402
from common.sim_generators import estimate_population_truth_study2, generate_study2_rep  # noqa: E402


def main() -> None:
    torch.set_default_dtype(torch.float64)
    rep = get_rep(default=1)
    out_dir = Path(os.getenv("DATA_DIR", THIS_DIR / "data2_ml"))
    n_truth = int(os.getenv("N_TRUTH", "0"))

    data = generate_study2_rep(rep=rep, dtype=torch.float64)
    if n_truth > 0:
        data["true_mean_population"] = estimate_population_truth_study2(n_truth=n_truth)

    save_pickle(data, out_dir / f"data_{rep}.pkl")
    print(
        f"Study II data saved: rep={rep}, n={data['responses_masked'].shape[0]}, "
        f"missing_rate={data['missing_rate'].item():.4f}, path={out_dir / f'data_{rep}.pkl'}"
    )


if __name__ == "__main__":
    main()
