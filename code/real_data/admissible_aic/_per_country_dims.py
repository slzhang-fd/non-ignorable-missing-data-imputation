"""Per-country AIC-min-among-admissible (K_1, K_2) lookup.

Admissibility rule (matches all_countries_table.py / admissible_aic_per_country.txt):
  - A configuration (K_1, K_2) is admissible if N / nu_full(K_1, K_2) >= 10.
  - For the 8 smallest-N countries (CY, IS, LV, PT, SK, ME, SI, NO) where no
    configuration clears 10:1, the smallest available model (1,1) is the
    operational choice.

The per-country (K_1, K_2) returned by `country_dims(country_idx)` is the
AIC-minimum among the admissible set, read from the 21-config AIC sweep
saved in per_country_selection/results_extension/summary_extension.pkl.
"""
import os
import pickle
from pathlib import Path

# Item / covariate layout (matches the ESS application)
N_CONT, N_BIN, N_ORD = 10, 0, 10
J          = N_CONT + N_BIN + N_ORD          # 20 items
MJ         = 4
N_COVS1    = 10

COUNTRY_NAMES = [
    "AT", "BE", "BG", "CH", "CY", "CZ", "DE", "DK", "EE",
    "ES", "FI", "FR", "GB", "HR", "HU", "IE", "IS", "IT",
    "LT", "LV", "ME", "NL", "NO", "PL", "PT", "RS", "SE",
    "SI", "SK",
]

# 16-configuration table grid (matches all_countries_table.py): drops (1,2),
# (9,2), (10,*), (11,*). Admissibility is defined on these cells.
_CONFIGS_16 = [(1, 1)]
for _K1 in range(2, 9):
    _CONFIGS_16.append((_K1, 1))
    _CONFIGS_16.append((_K1, 2))
_CONFIGS_16.append((9, 1))
_LABELS_16 = [f"({a},{b})" for a, b in _CONFIGS_16]

SMALL_N_SET = {"CY", "IS", "LV", "PT", "SK", "ME", "SI", "NO"}

_AIC_PKL = (
    Path(__file__).parent
    / ".."
    / "per_country_selection"
    / "results_extension"
    / "summary_extension.pkl"
)


def nu_full(K1: int, K2: int) -> int:
    nu_subst = N_CONT + (J - N_ORD) + (J * K1 - K1 * (K1 - 1) // 2) + N_ORD * MJ + K1 * N_COVS1
    nu_md    = J + (J * K2 - K2 * (K2 - 1) // 2) + K2 * K1 + K2 * N_COVS1
    return nu_subst + nu_md


def _load_aic_table():
    with open(_AIC_PKL, "rb") as f:
        s = pickle.load(f)
    return s["aic"], s["labels"], s["n_obs"].astype(int)


def _admissible_indices_16(country_idx: int, country_name: str, N: int):
    if country_name in SMALL_N_SET:
        return [0]
    idx = [k for k, (K1, K2) in enumerate(_CONFIGS_16)
           if N / nu_full(K1, K2) >= 10.0]
    return idx if idx else [0]


def country_dims(country_idx: int) -> tuple[int, int]:
    """Return (n_eta, n_xi) = AIC-min config within the admissible set for
    country_idx (alphabetical 0..28). Reads AIC values from the per-country
    sweep pickle."""
    aic, labels_21, n_obs = _load_aic_table()
    lbl21_to_idx = {l: i for i, l in enumerate(labels_21)}
    c = COUNTRY_NAMES[country_idx]
    N = int(n_obs[country_idx])
    admiss = _admissible_indices_16(country_idx, c, N)
    aic_vals = [(k, float(aic[country_idx, lbl21_to_idx[_LABELS_16[k]]]))
                for k in admiss]
    aicmin_k = min(aic_vals, key=lambda t: t[1])[0]
    K1, K2 = _CONFIGS_16[aicmin_k]
    # Sensitivity analysis (Supplement D.5): K1_OFFSET extra substantive factors, K2 unchanged
    K1 = K1 + int(os.environ.get("K1_OFFSET", "0"))
    return K1, K2


def all_country_dims() -> dict:
    """Return {country_name: (K1, K2)} for all 29 countries."""
    return {COUNTRY_NAMES[i]: country_dims(i) for i in range(len(COUNTRY_NAMES))}


if __name__ == "__main__":
    print("Per-country AIC-min-among-admissible (K_1, K_2):")
    for i, c in enumerate(COUNTRY_NAMES):
        K1, K2 = country_dims(i)
        print(f"  {i:>2}  {c:<2}  ({K1},{K2})")
