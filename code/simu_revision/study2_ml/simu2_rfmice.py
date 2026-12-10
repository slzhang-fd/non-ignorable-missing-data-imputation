"""Study II ML-comparator analysis: random-forest MICE + Rubin variance."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
REVISION_DIR = THIS_DIR.parent
PROJECT_ROOT = Path(os.getenv("PROJECT_ROOT", THIS_DIR.parents[1]))
sys.path.insert(0, str(REVISION_DIR))
sys.path.insert(0, str(PROJECT_ROOT))

from common.rf_impute_utils import RFImputeConfig, rf_mice_impute, rubin_mean_analysis  # noqa: E402
from common.run_utils import get_rep, load_pickle, save_pickle  # noqa: E402
from common.sim_params import STUDY2_DIMS  # noqa: E402


def main() -> None:
    rep = get_rep(default=1)
    data_dir = Path(os.getenv("DATA_DIR", THIS_DIR / "data2_ml"))
    out_dir = Path(os.getenv("RES_DIR", THIS_DIR / "res2_ml" / "rfmice"))
    data = load_pickle(data_dir / f"data_{rep}.pkl")
    Y_masked = data["responses_masked"].detach().cpu().numpy()
    dims = STUDY2_DIMS
    binary_cols = list(range(dims.n_cont, dims.n_items))

    config = RFImputeConfig(
        n_estimators=int(os.getenv("RF_TREES", "100")),
        max_iter=int(os.getenv("RF_MAX_ITER", "10")),
        tol=float(os.getenv("RF_TOL", "1e-4")),
        pmm_k=int(os.getenv("PMM_K", "5")),
        n_jobs=int(os.getenv("RF_N_JOBS", "1")),
    )
    m = int(os.getenv("MICE_M", "20"))
    burnin = int(os.getenv("MICE_BURNIN", "5"))

    result = {
        "method": "RF-MICE",
        "rep": rep,
        "true_mean_sample": data["true_mean_sample"],
        "true_mean_population": data.get("true_mean_population"),
        "missing_rate": data["missing_rate"],
        "m": m,
        "burnin": burnin,
    }
    start_time = time.time()
    try:
        completed = rf_mice_impute(
            Y_masked,
            binary_cols=binary_cols,
            m=m,
            burnin=burnin,
            config=config,
            random_state=rep,
        )
        for Y_imp in completed:
            for j in binary_cols:
                unique = set(np.unique(Y_imp[:, j]).tolist())
                if not unique.issubset({0.0, 1.0}):
                    raise RuntimeError(f"Binary column {j} has nonbinary imputed values: {unique}")
        beta_hat, beta_vars = rubin_mean_analysis(completed)
        result.update(
            {
                "failed": False,
                "beta_hat": torch.tensor(beta_hat, dtype=torch.float64),
                "beta_vars": torch.tensor(beta_vars, dtype=torch.float64),
                "variance_label": "Rubin total variance from RF-MICE",
            }
        )
    except Exception as exc:
        result.update({"failed": True, "error": repr(exc)})
        raise
    finally:
        result["runtime"] = time.time() - start_time
        save_pickle(result, out_dir / f"res_{rep}.pkl")
        print(f"saved {out_dir / f'res_{rep}.pkl'}; runtime={result['runtime']:.2f}s")


if __name__ == "__main__":
    main()
