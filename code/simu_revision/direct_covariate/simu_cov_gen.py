"""Data generation for the direct-covariate-effect sensitivity simulation."""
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
from common.sim_generators import (  # noqa: E402
    estimate_population_truth_direct_covariate,
    generate_direct_covariate_rep,
)


def _strength_label(delta: float) -> str:
    return f"delta_{delta:.3f}".replace(".", "p").replace("-", "m")


def main() -> None:
    torch.set_default_dtype(torch.float64)
    rep = get_rep(default=1)
    direct_strength = float(os.getenv("DIRECT_STRENGTH", "0.3"))
    out_root = Path(os.getenv("DATA_ROOT", THIS_DIR / "data_cov"))
    out_dir = out_root / _strength_label(direct_strength)
    n_truth = int(os.getenv("N_TRUTH", "0"))

    data = generate_direct_covariate_rep(
        rep=rep,
        direct_strength=direct_strength,
        dtype=torch.float64,
    )
    if n_truth > 0:
        data["true_mean_population"] = estimate_population_truth_direct_covariate(
            direct_strength=direct_strength,
            n_truth=n_truth,
        )

    save_pickle(data, out_dir / f"data_{rep}.pkl")
    print(
        f"Direct-covariate data saved: rep={rep}, direct_strength={direct_strength}, "
        f"n={data['responses_masked'].shape[0]}, missing_rate={data['missing_rate'].item():.4f}, "
        f"path={out_dir / f'data_{rep}.pkl'}"
    )


if __name__ == "__main__":
    main()
