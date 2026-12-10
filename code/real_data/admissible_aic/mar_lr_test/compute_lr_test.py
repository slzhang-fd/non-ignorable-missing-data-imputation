"""LR test of MNAR vs MAR per country at AIC-min-among-admissible (K1, K2).

Source of ll_MNAR / ll_MAR per country (best-of available, all rounds pooled):
  - paired_fits_extended/{c}_K{k1}_{k2}_rep{r}.pkl  (longer Adam 15000,
    no MySA, longer IS MC -- for the 11 still-non-rejected countries)
  - paired_fits_multi/{c}_K{k1}_{k2}_rep{r}.pkl     (multi-start, Adam 6000
    + MySA 3000, for the 14 originally-non-rejected countries)
  - paired_fits/{c}_K{k1}_{k2}_paired.pkl           (single paired fit,
    original round, present for all 29 countries)

For each country we take the max ll_MNAR and max ll_MAR across whatever
runs exist, on each side independently -- the proper MLEs.

  H0: W_kappa = 0 (MAR)
  H1: W_kappa free (MNAR)
  LR  = 2 * (ll_MNAR_hat - ll_MAR_hat)
  df  = K1 * K2
  p   = chi2.sf(LR, df)
"""
import pickle
import sys
from pathlib import Path

from scipy.stats import chi2

sys.path.insert(0, "..")
from _per_country_dims import COUNTRY_NAMES, country_dims  # noqa: E402

PAIRED_DIR    = Path("paired_fits")
MULTI_DIR     = Path("paired_fits_multi")
EXTENDED_DIR  = Path("paired_fits_extended")
N_REPS_MULTI    = 5
N_REPS_EXTENDED = 5
OUT_PATH        = Path("lr_test_results.txt")


def _scan_dir(d: Path, country, k1, k2, n_reps):
    """Return list of (ll_mnar, ll_mar) tuples and the number of reps found."""
    lls_mnar, lls_mar = [], []
    for r in range(n_reps):
        p = d / f"{country}_K{k1}_{k2}_rep{r}.pkl"
        if not p.exists():
            continue
        with open(p, "rb") as f:
            data = pickle.load(f)
        lls_mnar.append(float(data["mnar"]["ll"]))
        lls_mar.append( float(data["mar"]["ll"]))
    return lls_mnar, lls_mar


def gather_best(country: str, k1: int, k2: int):
    """Pool all available paired runs and return the per-side MLE summary."""
    all_mnar, all_mar = [], []
    used = []
    # extended
    e_mnar, e_mar = _scan_dir(EXTENDED_DIR, country, k1, k2, N_REPS_EXTENDED)
    if e_mnar:
        all_mnar += e_mnar; all_mar += e_mar
        used.append(f"ext{len(e_mnar)}")
    # multi
    m_mnar, m_mar = _scan_dir(MULTI_DIR, country, k1, k2, N_REPS_MULTI)
    if m_mnar:
        all_mnar += m_mnar; all_mar += m_mar
        used.append(f"multi{len(m_mnar)}")
    # original paired1
    p = PAIRED_DIR / f"{country}_K{k1}_{k2}_paired.pkl"
    if p.exists():
        with open(p, "rb") as f:
            d = pickle.load(f)
        all_mnar.append(float(d["mnar"]["ll"]))
        all_mar.append( float(d["mar"]["ll"]))
        used.append("p1")
    if not all_mnar:
        return None
    return {
        "ll_mnar_best": max(all_mnar),
        "ll_mar_best":  max(all_mar),
        "n_total":      len(all_mnar),
        "source":       "+".join(used),
        "lls_mnar":     all_mnar,
        "lls_mar":      all_mar,
    }


def _country_N(country, k1, k2):
    for d, tmpl in [
        (PAIRED_DIR,   f"{country}_K{k1}_{k2}_paired.pkl"),
        (MULTI_DIR,    f"{country}_K{k1}_{k2}_rep0.pkl"),
        (EXTENDED_DIR, f"{country}_K{k1}_{k2}_rep0.pkl"),
    ]:
        p = d / tmpl
        if p.exists():
            with open(p, "rb") as f:
                return int(pickle.load(f)["N"])
    raise FileNotFoundError(country)


def main():
    out = []
    out.append("LR test: MNAR vs MAR per country at AIC-min-among-admissible (K1, K2)")
    out.append("=" * 110)
    out.append("")
    out.append("Hypotheses:")
    out.append("  H0: W_kappa = 0 (MAR), fix_kappa=True")
    out.append("  H1: W_kappa free (MNAR), fix_kappa=False")
    out.append("")
    out.append("Three rounds of paired fits are pooled per country, taking the maximum ll")
    out.append("on each side over all available runs (the proper MLEs):")
    out.append("  - p1   : single paired fit (Adam 6000 + MySA 3000, IS M_burn=500/G=1000/IS=4000)")
    out.append("  - multi: 5 multi-start refits, same recipe (14 originally non-rej countries)")
    out.append("  - ext  : 5 extended refits with longer Adam (15000), no MySA,")
    out.append("           longer IS (M_burn=1000/G=2000/IS=10000) for the 11 still-non-rej countries")
    out.append("")
    out.append("Statistic:  LR = 2 * (ll_MNAR_hat - ll_MAR_hat)")
    out.append("Df:         K1 * K2 (number of free W_kappa entries)")
    out.append("p-value:    chi-squared(df) upper tail")
    out.append("")
    out.append("=" * 110)
    out.append("")
    hdr = (f"{'Country':<7} {'N':>5}  {'(K1,K2)':>7}  "
           f"{'ll_MNAR':>11} {'ll_MAR':>11}  {'LR':>9}  {'df':>3}  "
           f"{'p-value':>10}  {'source':>15}  Reject MAR @0.05?")
    out.append(hdr)
    out.append("-" * len(hdr))

    rows = []
    missing = []
    results = {}
    for ci, c in enumerate(COUNTRY_NAMES):
        k1, k2 = country_dims(ci)
        agg = gather_best(c, k1, k2)
        if agg is None:
            missing.append(c); continue
        try:
            agg["N"] = _country_N(c, k1, k2)
        except FileNotFoundError:
            missing.append(c); continue
        agg["k1"], agg["k2"] = k1, k2
        results[c] = agg

    order = sorted(results.keys(), key=lambda c: results[c]["N"])
    for c in order:
        r = results[c]
        N, k1, k2 = r["N"], r["k1"], r["k2"]
        lr = 2.0 * (r["ll_mnar_best"] - r["ll_mar_best"])
        df = k1 * k2
        pval = float(chi2.sf(lr, df)) if lr > 0 else 1.0
        rej = "yes" if pval < 0.05 else "no"
        rows.append((c, N, k1, k2, r["ll_mnar_best"], r["ll_mar_best"], lr, df, pval, rej, r["source"]))
        out.append(
            f"{c:<7} {N:>5}  ({k1},{k2}){'':>3}  "
            f"{r['ll_mnar_best']:>11.2f} {r['ll_mar_best']:>11.2f}  {lr:>9.2f}  {df:>3}  "
            f"{pval:>10.4g}  {r['source']:>15}  {rej}"
        )

    out.append("")
    if missing:
        out.append(f"MISSING fits: {missing}")
    if rows:
        n_total = len(rows)
        n_rej   = sum(1 for r in rows if r[9] == "yes")
        out.append(f"Summary: reject MAR at alpha=0.05 in {n_rej}/{n_total} countries.")

    txt = "\n".join(out) + "\n"
    OUT_PATH.write_text(txt)
    print(f"saved {OUT_PATH}")
    print()
    print(txt)


if __name__ == "__main__":
    main()
