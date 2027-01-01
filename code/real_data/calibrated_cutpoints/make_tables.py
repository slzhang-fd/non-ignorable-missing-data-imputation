# Tables and figure inputs of the ESS analysis with calibrated cutpoints, from the files written by
# calibrated_estimates.py (calib_long.csv, calib_extra.csv). Runs on a laptop in a few seconds.
#     python make_tables.py
# Writes to output/ess/calibrated_cutpoints/: the inputs of Figures 5, 6, S20, S21 and S23, Table 2 Panel B and
# the rows of Table S8; and to output/ess/companion_files/: ESS_sensitivity.csv and ESS_checks_D4.csv.
# Estimates are the mean over the five fits of a country and standard errors the median over the five fits.
from pathlib import Path
from statistics import NormalDist
import shutil
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[3]
ESS = ROOT / "output/ess"
OUT = ESS / "calibrated_cutpoints"
COMP = ESS / "companion_files"
ORD = ROOT / "code/real_data/ordered_responses/calibration/results"
(OUT / "figures").mkdir(parents=True, exist_ok=True); COMP.mkdir(exist_ok=True)
L = pd.read_csv(OUT / "calib_long.csv"); X = pd.read_csv(OUT / "calib_extra.csv")
SE = [c for c in L.columns if c.startswith("se_")]


def agg(o, t):
    g = L[(L.offset == o) & (L.tag == t)].groupby(["country", "quantity"])
    a = g[SE].median(); a["estimate"] = g.estimate.mean(); a["dk"] = g.exclude_DK.mean()
    a["sd"] = g.estimate.std(); a["n"] = g.estimate.size()
    return a.reset_index()


T = {(o, t): agg(o, t) for o in (0, 1, 2) for t in ("fix", "cal")}
def q(o, t, n): return T[(o, t)][T[(o, t)].quantity == n].set_index("country")

# 1. Inputs of Figures 5, 6 and S20: multiple-imputation columns with calibrated cutpoints,
#    complete-case columns as written by post_analysis_admissible.py and self_interest_admissible.py
GAP = "self_interest_gap_forest_cc_vs_mnar_low02_high_07.csv"
for f, n in (("top_income.csv", "G18"), ("bottom_income.csv", "G19"), (GAP, "gap")):
    p = pd.read_csv(ESS / "figures" / f)
    assert np.allclose(p.mi_estimate, q(0, "fix", n).estimate.loc[p.country]) and np.allclose(p.mi_se, q(0, "fix", n).se_rw.loc[p.country])
    p["mi_estimate"] = q(0, "cal", n).estimate.loc[p.country].to_numpy(); p["mi_se"] = q(0, "cal", n).se_rw.loc[p.country].to_numpy()
    p.to_csv(OUT / "figures" / f, index=False)

# 2. ESS_sensitivity.csv (Supplement D.2 and D.6): percentages and percentage points
unit = {"G18": "percent", "G19": "percent", "G26": "percent", "G27": "percent", "gap": "percentage_points", "corr": "correlation",
        "G18_D": "percentage_points", "G18_mean_S": "score_points", "G18_S": "percentage_points",
        "G19_D": "percentage_points", "G19_S": "percentage_points"}
FIXED = ["G18", "G19", "gap", "G18_D", "G18_S", "G19_D", "G19_S"]
rows = []
for c in sorted(L.country.unique()):
    for t, names, suf in (("cal", list(unit), ""), ("fix", FIXED, "_fixed_cutoff")):
        for n in names:
            a = q(0, t, n).loc[c]; sc = 1 if unit[n] in ("correlation", "score_points") else 100
            rows.append(dict(country=c, outcome=n + suf, unit=unit[n], estimate=sc * a.estimate, se_original=sc * a.se_rw,
                             se_weighted_derivative=sc * a.se_wd, se_design=sc * a.se_design, estimate_excluding_DK=sc * a.dk))
sens = pd.DataFrame(rows)
sens.to_csv(COMP / "ESS_sensitivity.csv", index=False, float_format="%.8f")
fixed_file = ESS / "design_and_information/ESS_sensitivity_fixed_cutoffs.csv"
if fixed_file.exists():   # the fixed-cutoff rows agree with the file written by design_and_information/summarize.py
    old = pd.read_csv(fixed_file).set_index(["country", "outcome"])
    new = sens.assign(outcome=sens.outcome.str.replace("_fixed_cutoff", "")).drop_duplicates(["country", "outcome"], keep="last").set_index(["country", "outcome"])
    for k in ("estimate", "se_original", "se_weighted_derivative", "se_design"):
        assert np.allclose(old[k], new.loc[old.index, k], atol=1e-6), k

# 3. ESS_checks_D4.csv (Supplement D.4 and D.9): column main with calibrated cutpoints, main_fixed_cutoff with fixed ones
e = pd.read_csv(COMP / "source/ESS_checks_D4_fixed_cutoffs.csv"); e["main_fixed_cutoff"] = np.nan
x = X[X.offset == 0].groupby("country").mean(numeric_only=True)
v = pd.read_csv(ORD / "validation_country.csv"); h = pd.read_csv(ORD / "holdout_pairs_country.csv")
def val(method, item, metric): return v[(v.method == method) & (v.item == item) & (v.metric == metric)].set_index("country").imp
def hold(method, anchor, metric): return h[(h.method == method) & (h.anchor == anchor) & (h.metric == metric)].set_index("country").imp


def put(mask, series=None, fixed=None):
    idx = e.index[mask]; cc = e.loc[idx, "country"]
    if fixed is not None: assert np.allclose(e.loc[idx, "main"], fixed.loc[cc], atol=1e-6)
    e.loc[idx, "main_fixed_cutoff"] = e.loc[idx, "main"]
    e.loc[idx, "main"] = np.nan if series is None else series.loc[cc].to_numpy()


ck, qu = e.check, e.quantity
put((ck == "original_sample") & (qu == "G18_unfairly_high"), 100 * q(0, "cal", "G18").estimate, 100 * q(0, "fix", "G18").estimate)
put((ck == "original_sample") & (qu == "income_group_gap"), 100 * q(0, "cal", "gap").estimate, 100 * q(0, "fix", "gap").estimate)
put(ck == "G18_respondents")
for k in range(10): put((ck == "F41_distribution") & (qu == f"category_{k}"), 100 * x[f"cal_F41_cat{k}"], 100 * x[f"fix_F41_cat{k}"])
put((ck == "F41_distribution") & (qu == "low_income"), 100 * x.cal_share_low, 100 * x.fix_share_low)
put((ck == "F41_distribution") & (qu == "high_income"), 100 * x.cal_share_high, 100 * x.fix_share_high)
put((ck == "masked_G18") & qu.str.startswith("category_"))
put((ck == "masked_G18") & (qu == "fair"), val("calibrated", "G18", "middle"), val("raw", "G18", "middle"))
put((ck == "masked_G18") & (qu == "unfairly_high"), val("calibrated", "G18", "high"), val("raw", "G18", "high"))
put((ck == "masked_G19") & (qu == "unfairly_low"), val("calibrated", "G19", "low"), val("raw", "G19", "low"))
put((ck == "masked_F41") & (qu == "low_income"), val("calibrated", "F41", "low"), val("raw", "F41", "low"))
put((ck == "masked_F41") & (qu == "high_income"), val("calibrated", "F41", "high"), val("raw", "F41", "high"))
for anchor in ("G18", "F41"):
    c2 = ck == "pairs_masked_" + anchor
    put(c2 & (qu == "income_group_gap"), hold("calibrated", anchor, "gap"), hold("raw", anchor, "gap"))
    put(c2 & qu.isin(["low_income", "high_income", "low_income_and_G18_unfairly_high", "high_income_and_G18_unfairly_high"]))
e = e[["country", "check", "quantity", "unit", "n_observed", "observed", "main", "main_fixed_cutoff", "alternative", "two_item_MAR"]]
e.to_csv(COMP / "ESS_checks_D4.csv", index=False, float_format="%.8f")

# 4. Input of Figure S23 (Supplement D.5): selected model and the models with one or two more factors
r = pd.read_csv(ESS / "sensitivity_K1/r24_summary_by_country.csv")
names = {"equality_G26": "G26", "equity_G27": "G27", "top_income_unfair_G18": "G18", "bottom_income_unfair_G19": "G19",
         "self_interest_gap": "gap", "corr_income_topinfr": "corr"}
out = []
for _, row in r.iterrows():
    n = names[row.estimand]; a = q(int(row.offset), "cal", n).loc[row.country]; b = q(0, "cal", n).loc[row.country]
    out.append(dict(country=row.country, N=row.N, K1_selected=row.K1_selected, offset=row.offset, K1=row.K1, estimand=row.estimand,
                    n_reps=int(a.n), mean_estimate=a.estimate, se_median=a.se_rw, sd_across_reps=a.sd, base_estimate=b.estimate,
                    base_se_median=b.se_rw, diff_vs_base=a.estimate - b.estimate, diff_over_base_se_median=(a.estimate - b.estimate) / b.se_rw,
                    se_ratio_median_vs_base=a.se_rw / b.se_rw, inside_base_ci95_median=abs(a.estimate - b.estimate) <= 1.96 * b.se_rw))
pd.DataFrame(out).to_csv(OUT / "r24_summary_by_country.csv", index=False)

# 5. Table 2, Panel B, and the values of Figure S21
x0 = X[X.offset == 0].groupby("country").mean(numeric_only=True)
labels = {"G18": ("top_income", "G18, top incomes unfairly high"), "G19": ("bottom_income", "G19, bottom incomes unfairly low"),
          "G26": ("equality", "G26, agree with equality"), "G27": ("equity", "G27, agree with equity")}
panel = []; heat = {}
for k, (fig, lab) in labels.items():
    s = q(0, "cal", k + "_S"); d = q(0, "cal", k + "_D")
    secc = 100 * pd.read_csv(ESS / "figures" / (fig + ".csv")).set_index("country").cc_se.loc[d.index]   # complete-case standard errors
    panel.append(dict(item=lab, nonresponse_rate_min=100 * x0["rate_" + k].min(), nonresponse_rate_max=100 * x0["rate_" + k].max(),
                      mean_S=100 * s.estimate.mean(), se_mean_S=100 * np.sqrt((s.se_rw ** 2).sum()) / len(s),
                      countries_S_beyond_1p96_se=int((s.estimate.abs() > 1.96 * s.se_rw).sum()),
                      largest_abs_D=100 * d.estimate.abs().max(), largest_abs_D_over_se_cc=(100 * d.estimate.abs() / secc).max()))
    heat[k] = 100 * s.estimate
pd.DataFrame(panel).to_csv(OUT / "table2_panelB.csv", index=False, float_format="%.4f")
H = pd.DataFrame(heat).loc[q(0, "cal", "G18_D").estimate.sort_values(ascending=False).index]
H.columns = ["G18 top unfairly high", "G19 bottom unfairly low", "Equality norm", "Equity norm"]
H.to_csv(OUT / "figures/selection_contrast_heatmap_values.csv", float_format="%.10f")

# 6. Rows of Table S8 (Supplement D.7): simultaneous 95% intervals over 29 countries
zb = round(NormalDist().inv_cdf(1 - .025 / 29), 3); gap = q(0, "cal", "gap"); cor = q(0, "cal", "corr"); lines = []
for i, c in enumerate(gap.index):
    if i and i % 5 == 0: lines.append(r"  \addlinespace[.3ex]")
    g, s = 100 * gap.estimate[c], 100 * gap.se_rw[c]; r_, sr = cor.estimate[c], cor.se_rw[c]
    lines.append(f"  {c} & ${g:.2f}$ & $[{g - zb * s:.2f},\\,{g + zb * s:.2f}]$ & ${r_:.3f}$ & $[{r_ - zb * sr:.3f},\\,{r_ + zb * sr:.3f}]$ \\\\")
(OUT / "tableS8_rows.tex").write_text("\n".join(lines) + "\n")

print(pd.DataFrame(panel).round(2).to_string(index=False))
print("written:", OUT, "and", COMP)
