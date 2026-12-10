"""Sensitivity of the ESS results to the number of substantive factors (Supplement, Section D.5).

Every country is refitted with one and with two more substantive factors than the selected number K1
(K1_OFFSET=1 and 2 in admissible_aic/run_admissible.sh), with K2 unchanged. This script reads the fits of the
selected model (offset 0) and the fits of the larger models that exist in admissible_aic/res, and recomputes the
main estimands with the functions of the post-analysis scripts:

  equality_G26, equity_G27, top_income_unfair_G18, bottom_income_unfair_G19
      my_trans (post_analysis_admissible.py) + mean_analysis_model, survey weights
  corr_income_topinfr
      select_data (post_analysis4_admissible.py) + corr_analysis_model, survey weights
  self_interest_gap
      self_interest_one_fit (self_interest_gradient_analysis.py), income groups F41 0-2
      and 7-9, as called by self_interest_admissible.py

Outputs (in --out, default output/ess/sensitivity_K1):
  r24_estimates_long.csv      country, N, K1_selected, offset, K1, rep, estimand, estimate, se
  r24_summary_by_country.csv  per country x offset x estimand, across the five fits, and versus offset 0
  r24_fit_diagnostics.csv     per fit: status, parameter count, W_kappa, flags
  r24_overview.txt            short digest of the above

The estimate of a country is the mean over its five fits. The columns `base_se_median`,
`diff_over_base_se_median`, `se_ratio_median_vs_base` and `inside_base_ci95_median` use the median standard error
over the fits, as in the paper; the columns se_min, se_mean and `se_paper` give other summaries for reference.

Run after setup_dirs.sh, from any folder (one thread, a few minutes; per-fit results are cached in --out):
    python3.11 code/real_data/sensitivity_K1/summarize_K1_sensitivity.py
"""
from __future__ import annotations

import argparse
import ast
import math
import os
import pickle
import re
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1]  # the code/ folder
AA = CODE / "real_data" / "admissible_aic"
ROOT = CODE.parent

# All fits are in admissible_aic/res; the file name carries the number of factors, so the fits of the
# selected model (offset 0) and of the larger models (offsets 1 and 2) do not collide.
RES_DIRS = {0: AA / "res", 1: AA / "res", 2: AA / "res"}
LOG_DIRS = {}  # Slurm logs are not used
DATA_CSV = CODE / "real_data" / "response_xcov_data.csv"
WEIGHTS_CSV = CODE / "real_data" / "post_weights.csv"

REPS = range(5)
ESTIMANDS = [
    "equality_G26",
    "equity_G27",
    "top_income_unfair_G18",
    "bottom_income_unfair_G19",
    "self_interest_gap",
    "corr_income_topinfr",
]
# SE aggregation used by the baseline script behind each figure
PAPER_SE = {e: "min" for e in ESTIMANDS}
PAPER_SE["self_interest_gap"] = "mean"
SE_FLAG_RATIO = 3.0


def load_names(path: Path, names: list[str], ns: dict) -> dict:
    """Execute only the named top-level functions / assignments of a baseline script.

    The baseline post-analysis scripts run their whole analysis at import, so the
    helper functions are taken from the source without running the rest.
    """
    tree = ast.parse(path.read_text())
    keep = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            keep.append(node)
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in node.targets):
            keep.append(node)
    found = {n.name if isinstance(n, ast.FunctionDef) else n.targets[0].id for n in keep}
    assert found == set(names), f"{path}: missing {set(names) - found}"
    exec(compile(ast.Module(keep, []), str(path), "exec"), ns)
    return ns


# ---- baseline code ----
os.environ.pop("K1_OFFSET", None)  # offsets are applied explicitly below
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "real_data"))
sys.path.insert(0, str(AA))
torch.set_default_dtype(torch.double)
torch.set_num_threads(1)

from depend_funcs_ig_poly import corr_analysis_model, mean_analysis_model  # noqa: E402
import self_interest_gradient_analysis as sia  # noqa: E402
from _per_country_dims import COUNTRY_NAMES, country_dims, nu_full  # noqa: E402

my_trans = load_names(AA / "post_analysis_admissible.py", ["my_trans"], {"torch": torch})["my_trans"]
_ns4 = load_names(AA / "post_analysis4_admissible.py", ["SELECTED_COLS", "select_data"], {"torch": torch})
select_data4, SELECTED_COLS4 = _ns4["select_data"], _ns4["SELECTED_COLS"]
KK_TOPINFR = SELECTED_COLS4.index("topinfr") - 1
# positions in the output of my_trans: sofrdst, sofrwrk, sofrpr, sofrprv, topinfr, btminfr, frprtpl
PART1_IDX = {"equality_G26": 0, "equity_G27": 1, "top_income_unfair_G18": 4, "bottom_income_unfair_G19": 5}


def kappa_from_params(params_hat: torch.Tensor, k1: int, k2: int) -> np.ndarray:
    """W_kappa (K2 x K1) from the flat params_hat written by real_analysis_admissible.py."""
    n_cont, n_ord, n_items, mj = 10, 10, 20, 4
    start = (
        n_cont  # log_sigma
        + (n_items - n_ord)  # W_alpha (continuous items)
        + (n_items * k1 - k1 * (k1 - 1) // 2)  # W_beta, lower triangular
        + n_ord * mj  # B
        + n_items  # W_gamma
        + (n_items * k2 - k2 * (k2 - 1) // 2)  # W_zeta, lower triangular
    )
    return params_hat[start : start + k2 * k1].detach().numpy().reshape(k2, k1)


def log_table(log_dir: Path) -> pd.DataFrame:
    """One row per Slurm log: country, rep, start time (file birth time), error markers."""
    rows = []
    if not log_dir.is_dir():
        return pd.DataFrame(columns=["country", "rep", "log", "start", "error"])
    outs = sorted(log_dir.glob("output_*.log"))
    if not outs:
        return pd.DataFrame(columns=["country", "rep", "log", "start", "error"])
    birth = dict(
        line.split(" ", 1)[::-1]
        for line in subprocess.run(
            ["stat", "-c", "%W %n", *map(str, outs)], capture_output=True, text=True, check=True
        ).stdout.splitlines()
    )
    for out in outs:
        with out.open() as f:
            first = f.readline()
        m = re.search(r"country=(\w+)\s+rep_idx=(\d+)", first)
        if not m:
            continue
        err = out.with_name(out.name.replace("output_", "error_"))
        err_txt = err.read_text(errors="replace") if err.exists() else ""
        marker = ""
        for pat in ["Traceback", "Killed", "oom", "CANCELLED", "Error"]:
            if re.search(pat, err_txt):
                marker = pat
                break
        rows.append(
            {"country": m.group(1), "rep": int(m.group(2)), "log": out.name, "start": float(birth[str(out)]), "error": marker}
        )
    df = pd.DataFrame(rows)
    # keep the latest log if a task was run more than once
    return df.sort_values("start").drop_duplicates(["country", "rep"], keep="last")


def analyse_fit(path: Path, ci: int, k1: int, k2: int, ctx: dict) -> dict:
    """All estimands and sanity values for one fit pickle."""
    with path.open("rb") as f:
        (responses_all, S_ij_all1, S_i_obs, D_hat_i_all, Lambda_hat,
         params_vars, params_vars1, _beta_hat, _beta_vars1, params_hat, _masked) = pickle.load(f)  # fmt: skip
    w = ctx["weights"][ctx["weights"][:, 0] == ci, 1]
    est, se = {}, {}

    # means of the binarised items (post_analysis_admissible.py)
    trans_y = [my_trans(r_, ctx["cols19"]) for r_ in responses_all]
    b_hat, b_var = mean_analysis_model(trans_y, S_ij_all1, S_i_obs, D_hat_i_all, Lambda_hat, w)
    for name, j in PART1_IDX.items():
        est[name], se[name] = float(b_hat[j]), sia.safe_se_from_var(b_var[j])

    # correlation of household income with G18 (post_analysis4_admissible.py)
    corr_y = [select_data4(r_, ctx["cols20"], KK_TOPINFR) for r_ in responses_all]
    rho, rho_var = corr_analysis_model(corr_y, S_ij_all1, S_i_obs, D_hat_i_all, Lambda_hat, w)
    est["corr_income_topinfr"] = float(rho.detach().reshape(-1)[0])
    se["corr_income_topinfr"] = sia.safe_se_from_var(rho_var.detach().reshape(-1)[0])

    # self-interest gap (self_interest_admissible.py -> sia.run_analysis)
    si = sia.self_interest_one_fit(
        raw_country=ctx["raw_by_country"][ci],
        responses_all=[sia._as_double_tensor(x) for x in responses_all],
        response_cols=ctx["response_cols"],
        weights=sia.weights_for_country(ctx["weights_sia"], ci),
        income_var="hinctnta",
        top_var="topinfr",
        grouping="fixed",  # low income = F41 categories 0-2, high income = 7-9 (midpoint thresholds)
        low_threshold=0.25,
        high_threshold=0.65,
        low_quantile=0.2,
        high_quantile=0.7,
        top_threshold=0.45,
        S_ij_all1=[sia._as_double_tensor(x) for x in S_ij_all1],
        S_i_obs=sia._as_double_tensor(S_i_obs),
        D_hat_i_all=sia._as_double_tensor(D_hat_i_all),
        Lambda_hat=sia._as_double_tensor(Lambda_hat),
    )
    est["self_interest_gap"] = float(si["mnar_gap_low_minus_high"])
    se["self_interest_gap"] = float(si.get("se_mnar_gap_low_minus_high", float("nan")))

    kappa = kappa_from_params(params_hat, k1, k2)
    return {
        "N": int(responses_all[0].shape[0]),
        "est": est,
        "se": se,
        "n_copies": len(responses_all),
        "n_params": int(params_hat.numel()),
        "n_params_expected": int(nu_full(k1, k2)),
        "params_nonfinite": int((~torch.isfinite(params_hat)).sum()),
        "params_max_abs": float(params_hat.abs().max()),
        "W_kappa": ";".join(f"{v:.4f}" for v in kappa.reshape(-1)),
        "W_kappa_norm": float(np.linalg.norm(kappa)),
        "param_var_sandwich_nonpos": int((~(params_vars > 0)).sum()),
        "param_var_Iobs_nonpos": int((~(params_vars1 > 0)).sum()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "output" / "ess" / "sensitivity_K1"))
    ap.add_argument("--offsets", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---- data and weights, loaded as the baseline scripts load them ----
    weights = torch.tensor(pd.read_csv(WEIGHTS_CSV, header=0).values, dtype=torch.double)
    df_resp = pd.read_csv(DATA_CSV, header=0)
    _, response_cols, raw_by_country = sia.load_raw_by_country(DATA_CSV)
    all_income = torch.cat([raw[:, response_cols.index("hinctnta")] for raw in raw_by_country.values()])
    low_thr, high_thr, _ = sia.infer_default_income_thresholds(all_income)
    ctx = {
        "weights": weights,
        "weights_sia": sia.load_weights(WEIGHTS_CSV),
        "cols19": list(df_resp.columns[1:20]),  # post_analysis_admissible.py
        "cols20": list(df_resp.columns[1:21]),  # post_analysis4_admissible.py
        "response_cols": response_cols,
        "raw_by_country": raw_by_country,
        "low_threshold": low_thr,
        "high_threshold": high_thr,
    }
    n_by_country = {c: int((df_resp["cntry"] == i).sum()) for i, c in enumerate(COUNTRY_NAMES)}
    selected = {c: country_dims(i) for i, c in enumerate(COUNTRY_NAMES)}

    cache_path = out / "cache_per_fit.pkl"
    cache = {}
    if cache_path.exists() and not args.no_cache:
        with cache_path.open("rb") as f:
            cache = pickle.load(f)

    long_rows, diag_rows = [], []
    for off in args.offsets:
        logs = log_table(LOG_DIRS[off]).set_index(["country", "rep"]) if off in LOG_DIRS else None
        for ci, c in enumerate(COUNTRY_NAMES):
            k1_sel, k2 = selected[c]
            k1 = k1_sel + off
            for rep in REPS:
                path = RES_DIRS[off] / f"{c}_K{k1}_{k2}_rep{rep}.pkl"
                diag = {"country": c, "N": n_by_country[c], "K1_selected": k1_sel, "offset": off, "K1": k1, "K2": k2,
                        "rep": rep, "file": path.name}  # fmt: skip
                has_log = logs is not None and (c, rep) in logs.index
                if has_log:
                    diag["log"] = logs.loc[(c, rep), "log"]
                    diag["log_error"] = logs.loc[(c, rep), "error"]
                if not path.exists():
                    diag["status"] = ("failed" if has_log and diag["log_error"] else "running_or_incomplete") if has_log else "not_started"
                    diag_rows.append(diag)
                    continue
                st = path.stat()
                key = (str(path), st.st_mtime_ns, st.st_size)
                if key not in cache:
                    try:
                        cache[key] = analyse_fit(path, ci, k1, k2, ctx)
                    except Exception as exc:  # a fit that cannot be analysed is reported, not skipped silently
                        diag["status"] = f"analysis_error: {type(exc).__name__}: {exc}"[:200]
                        diag_rows.append(diag)
                        continue
                    print(f"analysed offset={off} {path.name}", flush=True)
                res = cache[key]
                assert res["N"] == n_by_country[c]
                diag.update({k: v for k, v in res.items() if k not in ("est", "se", "N")})
                diag["status"] = "done"
                diag["pkl_MB"] = round(st.st_size / 2**20, 1)
                diag["finished"] = pd.Timestamp(st.st_mtime, unit="s", tz="Asia/Shanghai").strftime("%Y-%m-%d %H:%M")
                if has_log and logs.loc[(c, rep), "start"] > 0:
                    diag["wall_time_min"] = round((st.st_mtime - logs.loc[(c, rep), "start"]) / 60, 1)
                diag_rows.append(diag)
                for e in ESTIMANDS:
                    long_rows.append({"country": c, "N": n_by_country[c], "K1_selected": k1_sel, "offset": off, "K1": k1,
                                      "rep": rep, "estimand": e, "estimate": res["est"][e], "se": res["se"][e]})  # fmt: skip
        with cache_path.open("wb") as f:
            pickle.dump(cache, f)

    long = pd.DataFrame(long_rows)
    diag = pd.DataFrame(diag_rows)
    long.to_csv(out / "r24_estimates_long.csv", index=False)

    # ---- flags per fit ----
    long["bad_value"] = ~(np.isfinite(long["estimate"]) & np.isfinite(long["se"]))
    med = long.groupby(["country", "offset", "estimand"])["se"].transform("median")
    long["se_ratio_to_rep_median"] = long["se"] / med
    long["extreme_se"] = long["se_ratio_to_rep_median"] > SE_FLAG_RATIO
    flag = (
        long[long["bad_value"] | long["extreme_se"]]
        .assign(msg=lambda d: d["estimand"] + np.where(d["bad_value"], ":non-finite", ":se>3x-median"))
        .groupby(["country", "offset", "rep"])["msg"]
        .agg("|".join)
        .rename("estimand_flags")
        .reset_index()
    )
    diag = diag.merge(flag, on=["country", "offset", "rep"], how="left")
    diag["estimand_flags"] = diag["estimand_flags"].fillna("")
    if "n_params" in diag:
        done = diag["status"] == "done"
        diag.loc[done, "param_count_ok"] = diag.loc[done, "n_params"] == diag.loc[done, "n_params_expected"]
    diag.to_csv(out / "r24_fit_diagnostics.csv", index=False)

    # ---- per country x offset x estimand, across reps ----
    def agg(g: pd.DataFrame) -> pd.Series:
        se = g["se"].to_numpy(dtype=float)
        se_min, se_mean = np.nanmin(se), np.nanmean(se)
        return pd.Series(
            {
                "n_reps": len(g),
                "mean_estimate": g["estimate"].mean(),
                "se_paper": se_min if PAPER_SE[g.name[-1]] == "min" else se_mean,
                "se_min": se_min,
                "se_mean": se_mean,
                "se_median": np.nanmedian(se),
                "se_max": np.nanmax(se),
                "sd_across_reps": g["estimate"].std(ddof=1) if len(g) > 1 else np.nan,
            }
        )

    keys = ["country", "N", "K1_selected", "offset", "K1", "estimand"]
    summ = long.groupby(keys, sort=False)[["estimate", "se"]].apply(agg).reset_index()
    base = summ[summ["offset"] == 0].set_index(["country", "estimand"])[
        ["mean_estimate", "se_paper", "sd_across_reps", "n_reps", "se_median"]
    ]
    base.columns = ["base_estimate", "base_se_paper", "base_sd_across_reps", "base_n_reps", "base_se_median"]
    summ = summ.merge(base.reset_index(), on=["country", "estimand"], how="left")
    summ["diff_vs_base"] = summ["mean_estimate"] - summ["base_estimate"]
    summ["diff_over_base_se"] = summ["diff_vs_base"] / summ["base_se_paper"]
    summ["se_ratio_vs_base"] = summ["se_paper"] / summ["base_se_paper"]
    summ["inside_base_ci95"] = summ["diff_vs_base"].abs() <= 1.96 * summ["base_se_paper"]
    # Monte Carlo noise of the difference of two rep means
    summ["mc_se_of_diff"] = np.sqrt(
        summ["sd_across_reps"] ** 2 / summ["n_reps"] + summ["base_sd_across_reps"] ** 2 / summ["base_n_reps"]
    )
    # median SE across reps, for all six estimands and for both the baseline and the new fits
    summ["diff_over_base_se_median"] = summ["diff_vs_base"] / summ["base_se_median"]
    summ["se_ratio_median_vs_base"] = summ["se_median"] / summ["base_se_median"]
    summ["inside_base_ci95_median"] = summ["diff_vs_base"].abs() <= 1.96 * summ["base_se_median"]
    summ["n_reps"] = summ["n_reps"].astype(int)
    new_cols = ["base_se_median", "diff_over_base_se_median", "se_ratio_median_vs_base", "inside_base_ci95_median"]
    summ = summ[[c for c in summ.columns if c not in new_cols] + new_cols]  # existing columns first, unchanged
    summ.to_csv(out / "r24_summary_by_country.csv", index=False)

    # ---- digest ----
    lines = []
    st = diag.groupby(["offset", "status"]).size().unstack(fill_value=0)
    lines += ["Fit status by offset", st.to_string(), ""]
    for off in sorted(summ["offset"].unique()):
        if off == 0:
            continue
        s = summ[summ["offset"] == off]
        lines.append(f"Offset {off} versus baseline (countries with at least one fit: {s['country'].nunique()}/29)")
        for label, c_d, c_in, c_r in [
            ("SE = median across reps", "diff_over_base_se_median", "inside_base_ci95_median", "se_ratio_median_vs_base"),
            ("for reference, SE = se_paper (minimum across reps; mean for self_interest_gap)",
             "diff_over_base_se", "inside_base_ci95", "se_ratio_vs_base"),
        ]:  # fmt: skip
            tab = s.groupby("estimand", sort=False).agg(
                countries=("country", "nunique"),
                min_reps=("n_reps", "min"),
                max_abs_diff=("diff_vs_base", lambda x: x.abs().max()),
                median_abs_diff_over_se=(c_d, lambda x: x.abs().median()),
                max_abs_diff_over_se=(c_d, lambda x: x.abs().max()),
                outside_base_ci95=(c_in, lambda x: int((~x).sum())),
                median_se_ratio=(c_r, "median"),
                max_se_ratio=(c_r, "max"),
            )
            lines += [f"  {label}", tab.to_string(float_format=lambda v: f"{v:.4f}"), ""]
    bad = diag[(diag["status"] != "done") | (diag["estimand_flags"] != "")]
    bad = bad[bad["status"].ne("not_started") & bad["status"].ne("running_or_incomplete")]
    lines.append(f"Fits failed or flagged: {len(bad)}")
    if len(bad):
        lines.append(bad[["country", "offset", "K1", "rep", "status", "estimand_flags"]].to_string(index=False))
    if "wall_time_min" in diag:
        wt = diag.dropna(subset=["wall_time_min"]).groupby(["offset", "K1"])["wall_time_min"].agg(["count", "median", "max"])
        lines += ["", "Wall time per fit (minutes) by offset and K1", wt.to_string(float_format=lambda v: f"{v:.0f}")]
    text = "\n".join(lines)
    (out / "r24_overview.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
