"""Panel-pooled LR test of MNAR against MAR across the 29 ESS countries.

The supplement quotes the pooled p-value in the caption of the per-country
LR table. This script computes the pooled statistic from the same best-of-all-rounds
log-likelihoods that compute_lr_test.py uses:

    LR_panel = sum_c 2 * (ll_MNAR_c - ll_MAR_c)
    df_panel = sum_c K1_c * K2_c
    p_panel  = chi2.sf(LR_panel, df_panel)

It prints the raw sum (the version that matches the number in the paper) and,
for information, the sum with negative per-country statistics set to zero.

Run from real_data/admissible_aic/mar_lr_test/ after the paired fits exist:
    python3.11 compute_panel_lr.py
"""
import sys

from scipy.stats import chi2

sys.path.insert(0, "..")
from _per_country_dims import COUNTRY_NAMES, country_dims  # noqa: E402

from compute_lr_test import gather_best  # noqa: E402


def main():
    lr_raw, lr_clip, df = 0.0, 0.0, 0
    n = 0
    for ci, c in enumerate(COUNTRY_NAMES):
        k1, k2 = country_dims(ci)
        agg = gather_best(c, k1, k2)
        if agg is None:
            print(f"missing fits for {c}; skipped")
            continue
        lr = 2.0 * (agg["ll_mnar_best"] - agg["ll_mar_best"])
        lr_raw += lr
        lr_clip += max(lr, 0.0)
        df += k1 * k2
        n += 1
    print(f"countries used: {n}, df = {df}")
    print(f"raw sum     : LR = {lr_raw:.2f}, p = {chi2.sf(lr_raw, df):.3g}")
    print(f"clipped at 0: LR = {lr_clip:.2f}, p = {chi2.sf(lr_clip, df):.3g}")


if __name__ == "__main__":
    main()
