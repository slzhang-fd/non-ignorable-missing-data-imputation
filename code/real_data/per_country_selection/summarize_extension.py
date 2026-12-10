"""Aggregate the 29-country, 21-config, Bentler-filtered AIC/BIC sweep.

Reads each fits_extension/{country}_cfg_{config_idx}.pkl and builds:
  - 29 x 21 matrices of AIC, BIC, IS log-lik, ESS_min, k_full
  - With np.nan in cells that were intentionally skipped under the
    Bentler filter (N / nu_full < 5)
  - With np.nan in cells that should have run but didn't (flagged as
    "MISSING" warnings)

Outputs:
  results_extension/summary_extension.pkl
  results_extension/aic_extension.tex   -- 29-row x 21-col table
  results_extension/bic_extension.tex
"""
import pickle
from pathlib import Path

import numpy as np

# --- 29-country canonical alphabetical-code list (matches fit_extension.py) ---
COUNTRY_NAMES = [
    "AT", "BE", "BG", "CH", "CY", "CZ", "DE", "DK", "EE",
    "ES", "FI", "FR", "GB", "HR", "HU", "IE", "IS", "IT",
    "LT", "LV", "ME", "NL", "NO", "PL", "PT", "RS", "SE",
    "SI", "SK",
]
COUNTRY_FULL = {
    "AT": "Austria", "BE": "Belgium", "BG": "Bulgaria", "CH": "Switzerland",
    "CY": "Cyprus", "CZ": "Czech Republic", "DE": "Germany", "DK": "Denmark",
    "EE": "Estonia", "ES": "Spain", "FI": "Finland", "FR": "France",
    "GB": "Great Britain", "HR": "Croatia", "HU": "Hungary", "IE": "Ireland",
    "IS": "Iceland", "IT": "Italy", "LT": "Lithuania", "LV": "Latvia",
    "ME": "Montenegro", "NL": "Netherlands", "NO": "Norway", "PL": "Poland",
    "PT": "Portugal", "RS": "Serbia", "SE": "Sweden", "SI": "Slovenia",
    "SK": "Slovakia",
}

# --- 21-config candidate grid ---
N_ETA_ALL = [1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11]
N_XI_ALL  = [1, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2,  1,  2,  1,  2]
LABELS    = [f"({a},{b})" for a, b in zip(N_ETA_ALL, N_XI_ALL)]
N_CFG     = len(LABELS)

# Bentler threshold (matches fit_extension.py)
BENTLER_THRESHOLD = 5.0

# Parameter-count helpers (mirror fit_extension.py exactly)
N_CONT, N_BIN, N_ORD = 10, 0, 10
N_ITEMS = N_CONT + N_BIN + N_ORD
N_COVS1 = 10
MJ = 4


def nu_subst(K1: int) -> int:
    tril = N_ITEMS * K1 - K1 * (K1 - 1) // 2
    return N_CONT + (N_ITEMS - N_ORD) + tril + N_ORD * MJ + K1 * N_COVS1


def nu_md(K1: int, K2: int) -> int:
    tril = N_ITEMS * K2 - K2 * (K2 - 1) // 2
    return N_ITEMS + tril + K2 * K1 + K2 * N_COVS1


def nu_full(K1: int, K2: int) -> int:
    return nu_subst(K1) + nu_md(K1, K2)


FITS = Path("fits_extension")
OUT  = Path("results_extension")
OUT.mkdir(exist_ok=True)


def load_grid():
    """Return matrices indexed [country, config]; np.nan for infeasible or
    truly-missing cells. Returns also: feasibility mask (True if Bentler
    ratio >= 5), missing list (feasible cells without a pickle)."""
    nC, nR = len(COUNTRY_NAMES), N_CFG
    aic      = np.full((nC, nR), np.nan)
    bic      = np.full((nC, nR), np.nan)
    ll_is    = np.full((nC, nR), np.nan)
    k_full   = np.full((nC, nR), np.nan)
    ess_med  = np.full((nC, nR), np.nan)
    ess_min  = np.full((nC, nR), np.nan)
    bentler  = np.full((nC, nR), np.nan)
    n_obs    = np.zeros(nC, dtype=int)
    feasible = np.zeros((nC, nR), dtype=bool)
    missing  = []

    # Determine N per country from any one fit, OR infer from first existing pickle
    # First pass: figure out which cells SHOULD exist (Bentler-feasible).
    # We do this purely from formula: need country N.
    # Easiest path: read N from the CSV directly.
    import pandas as pd
    df = pd.read_csv("../response_xcov_data.csv")
    counts = df["cntry"].value_counts().sort_index()
    for i, c in enumerate(COUNTRY_NAMES):
        n_obs[i] = int(counts[i])

    # Mark feasibility from Bentler rule
    for ci in range(nC):
        for ri, (K1, K2) in enumerate(zip(N_ETA_ALL, N_XI_ALL)):
            if n_obs[ci] / nu_full(K1, K2) >= BENTLER_THRESHOLD:
                feasible[ci, ri] = True
                bentler[ci, ri] = n_obs[ci] / nu_full(K1, K2)

    # Second pass: load actual fits
    for ci, c in enumerate(COUNTRY_NAMES):
        for ri in range(nR):
            p = FITS / f"{c}_cfg_{ri}.pkl"
            if p.exists():
                with open(p, "rb") as f: r = pickle.load(f)
                aic[ci, ri]     = r["aic"]
                bic[ci, ri]     = r["bic"]
                ll_is[ci, ri]   = r["ll_is"]
                k_full[ci, ri]  = r["k_full"]
                ess_med[ci, ri] = r["ess_med"]
                ess_min[ci, ri] = r["ess_min"]
            elif feasible[ci, ri]:
                missing.append(str(p))

    return aic, bic, ll_is, k_full, ess_med, ess_min, bentler, n_obs, feasible, missing


def fmt_cell(v, is_min: bool, is_feasible: bool) -> str:
    if not is_feasible:
        return "  .  "   # Bentler-infeasible, intentionally blank
    if not np.isfinite(v):
        return " n/a "
    s = f"{int(round(v))}"
    return f"*{s}*" if is_min else s


def print_matrix(mat, name: str, n_obs, feasible):
    """Console pretty-print of a 29 x 21 matrix with row-min marked."""
    print(f"=== {name} (29 countries x 21 configs, "
          f"6000-iter MNAR-only, Bentler-filtered) ===")
    print(f"{'Country':<8}{'N':>5}  " + "  ".join(f"{l:>6}" for l in LABELS))
    for ci, c in enumerate(COUNTRY_NAMES):
        row = mat[ci]
        feas_row = feasible[ci]
        # Find argmin among feasible AND finite cells
        valid = feas_row & np.isfinite(row)
        if valid.any():
            jmin = int(np.where(valid, row, np.inf).argmin())
        else:
            jmin = -1
        cells = []
        for k, v in enumerate(row):
            cells.append(fmt_cell(v, is_min=(k == jmin), is_feasible=bool(feas_row[k])))
        print(f"{c:<8}{int(n_obs[ci]):>5}  " + "  ".join(f"{x:>6}" for x in cells))
    print()


def main():
    aic, bic, ll_is, k_full, ess_med, ess_min, bentler, n_obs, feasible, missing = load_grid()

    # Coverage report
    n_feasible_total = int(feasible.sum())
    n_completed = int(np.isfinite(aic).sum())
    print(f"Feasible (country, config) cells (Bentler ratio >= 5): {n_feasible_total}")
    print(f"Completed fits found in fits_extension/             : {n_completed}")
    if missing:
        print(f"MISSING (feasible but no pickle): {len(missing)} cells. First 10:")
        for p in missing[:10]:
            print(f"  {p}")
    else:
        print("All feasible cells have a corresponding fit. ✓")
    print()

    print_matrix(aic, "AIC", n_obs, feasible)
    print_matrix(bic, "BIC", n_obs, feasible)

    # Selection per country (within feasible & finite cells)
    print("=== Selected (K_1, K_2) per country ===")
    print(f"{'Country':<16}{'N':>5}  {'AIC->':>7}  {'BIC->':>7}  "
          f"{'(largest feas.)':>18}")
    for ci, c in enumerate(COUNTRY_NAMES):
        feas_row = feasible[ci]
        valid = feas_row & np.isfinite(aic[ci])
        if not valid.any():
            print(f"{COUNTRY_FULL[c]:<16}{int(n_obs[ci]):>5}     n/a      n/a")
            continue
        ai = int(np.where(valid, aic[ci], np.inf).argmin())
        bi = int(np.where(valid, bic[ci], np.inf).argmin())
        # largest feasible config (max nu_full among feasible)
        nu_per_cfg = np.array([nu_full(K1, K2) for K1, K2 in zip(N_ETA_ALL, N_XI_ALL)])
        feas_idx = np.where(feas_row)[0]
        lg = feas_idx[int(np.argmax(nu_per_cfg[feas_idx]))]
        print(f"{COUNTRY_FULL[c]:<16}{int(n_obs[ci]):>5}  "
              f"{LABELS[ai]:>7}  {LABELS[bi]:>7}  {LABELS[lg]:>18}")
    print()

    # Compare AIC@6000-iter MNAR-only vs prior 3000-iter 2-stage values where available.
    # The prior summary_tables_12cfg.pkl uses 12 configs in order
    #   [(1,1), (2,1), (2,2), (3,1), (3,2), (4,1), (4,2), (5,1), (5,2), (6,1), (6,2), (7,1)]
    # which matches our new indices 0..11 exactly.
    prior_path = Path("../res_selection_aic_refined/summary_tables_12cfg.pkl")
    if prior_path.exists():
        with open(prior_path, "rb") as f:
            prior = pickle.load(f)
        prior_labels = prior["labels"]
        # Sanity: prior labels 0..11 must match our labels 0..11
        for j in range(12):
            assert prior_labels[j] == LABELS[j], \
                f"prior label mismatch at idx {j}: {prior_labels[j]} vs {LABELS[j]}"
        prior_aic = np.asarray(prior["aic"])    # shape (9, 12)
        prior_countries = prior["countries"]
        print("=== AIC: new 6000-iter MNAR-only vs prior 3000-iter 2-stage ===")
        print("(showing 9 countries that appear in both; first 12 configs only)")
        print("(format: new / old (delta); negative delta = new is lower/better)")
        print(f"{'Country':<5}  " + "  ".join(f"{l:>22}" for l in LABELS[:6]))
        for c in prior_countries:
            if c not in COUNTRY_NAMES: continue
            ci = COUNTRY_NAMES.index(c)
            pi = prior_countries.index(c)
            cells = []
            for j in range(6):
                a_new = aic[ci, j]
                a_old = prior_aic[pi, j]
                if np.isfinite(a_new) and np.isfinite(a_old):
                    d = a_new - a_old
                    cells.append(f"{int(round(a_new)):>5}/{int(round(a_old)):>5}({d:+5.0f})")
                else:
                    cells.append("                  n/a")
            print(f"{c:<5}  " + "  ".join(cells))
        # Second batch of 6 columns
        print(f"{'Country':<5}  " + "  ".join(f"{l:>22}" for l in LABELS[6:12]))
        for c in prior_countries:
            if c not in COUNTRY_NAMES: continue
            ci = COUNTRY_NAMES.index(c)
            pi = prior_countries.index(c)
            cells = []
            for j in range(6, 12):
                a_new = aic[ci, j]
                a_old = prior_aic[pi, j]
                if np.isfinite(a_new) and np.isfinite(a_old):
                    d = a_new - a_old
                    cells.append(f"{int(round(a_new)):>5}/{int(round(a_old)):>5}({d:+5.0f})")
                else:
                    cells.append("                  n/a")
            print(f"{c:<5}  " + "  ".join(cells))
        print()

    # ESS diagnostics: print ESS_min table
    print("=== ESS_min diagnostics (out of 4000); '.' = Bentler-infeasible ===")
    print(f"{'Country':<8} " + "  ".join(f"{l:>6}" for l in LABELS))
    for ci, c in enumerate(COUNTRY_NAMES):
        cells = []
        for k, v in enumerate(ess_min[ci]):
            if not feasible[ci, k]:
                cells.append("  .  ")
            elif np.isfinite(v):
                cells.append(f"{int(v):>5}")
            else:
                cells.append("  ?  ")
        print(f"{c:<8} " + "  ".join(f"{x:>6}" for x in cells))
    # Flag cells with ESS_min < 50 (rule of thumb)
    low_ess = []
    for ci, c in enumerate(COUNTRY_NAMES):
        for k in range(N_CFG):
            if feasible[ci, k] and np.isfinite(ess_min[ci, k]) and ess_min[ci, k] < 50:
                low_ess.append((c, LABELS[k], int(ess_min[ci, k])))
    if low_ess:
        print()
        print(f"Cells with ESS_min < 50 (IS estimate unreliable):")
        for c, lab, e in low_ess:
            print(f"  {c} {lab}: ESS_min = {e}")

    # Save aggregated artifact
    summary = {
        "countries": COUNTRY_NAMES,
        "country_full": COUNTRY_FULL,
        "n_obs": n_obs,
        "labels": LABELS, "n_eta_all": N_ETA_ALL, "n_xi_all": N_XI_ALL,
        "aic": aic, "bic": bic, "ll_is": ll_is, "k_full": k_full,
        "ess_med": ess_med, "ess_min": ess_min,
        "bentler_ratio": bentler,
        "feasible": feasible,
        "missing": missing,
        "protocol": "mnar_only_6000iters_bentler_filtered",
    }
    with open(OUT / "summary_extension.pkl", "wb") as f:
        pickle.dump(summary, f)
    print()
    print(f"wrote {OUT / 'summary_extension.pkl'}")

    # LaTeX tables: AIC and BIC
    for name, mat, fn in [("AIC", aic, "aic_extension.tex"),
                          ("BIC", bic, "bic_extension.tex")]:
        rows = []
        for ci, c in enumerate(COUNTRY_NAMES):
            feas_row = feasible[ci]
            valid = feas_row & np.isfinite(mat[ci])
            jmin = int(np.where(valid, mat[ci], np.inf).argmin()) if valid.any() else -1
            cells = []
            for k, v in enumerate(mat[ci]):
                if not feas_row[k]:
                    cells.append("--")          # Bentler-infeasible
                elif not np.isfinite(v):
                    cells.append("\\,?\\,")     # feasible but missing
                else:
                    s = f"{int(round(v))}"
                    cells.append(f"\\textbf{{{s}}}" if k == jmin else s)
            rows.append(f"  {c} & {int(n_obs[ci])} & " + " & ".join(cells) + r" \\")
        hdr = " & ".join(LABELS)
        body = "\n".join(rows)
        tex = (
            "\\begin{table}[H]\n  \\centering\n  \\linespread{1}\\selectfont\n"
            "  \\setlength{\\tabcolsep}{3pt}\n  \\scriptsize\n"
            f"  \\caption{{{name} statistics across all 29 ESS countries and "
            f"the 21-configuration grid $(K_1, K_2) \\in \\{{(1,1),\\ldots,(11,2)\\}}$. "
            f"Fits use the MNAR-only protocol (Adam, 6000 iterations, "
            f"$\\texttt{{fix\\_kappa}}=$False from start). Marginal log-likelihood "
            f"computed via posterior importance sampling. Cells marked '--' are "
            f"Bentler-infeasible ($N/\\nu_{{\\mathrm{{full}}}} < 5$) and were not "
            f"fitted. Row minima within feasible cells are in bold.}}\n"
            f"  \\label{{table:{name.lower()}_extension_29x21}}\n"
            f"  \\begin{{tabular}}{{@{{}}l r *{{{N_CFG}}}{{r}} @{{}}}}\n"
            "  \\toprule\n"
            f"  Country & $N$ & {hdr} \\\\\n"
            "  \\midrule\n"
            f"{body}\n  \\bottomrule\n  \\end{{tabular}}\n\\end{{table}}\n"
        )
        (OUT / fn).write_text(tex)
        print(f"wrote {OUT / fn}")


if __name__ == "__main__":
    main()
