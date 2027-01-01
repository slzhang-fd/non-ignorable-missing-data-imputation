# Table S12 and the numbers quoted in Supplement D.10: estimates with kappa held fixed at 0, at twice and at five
# times its estimate, next to the main analysis. Reads the files written by refit_estimates.py
# (output/ess/sensitivity_kappa/MODE_long.csv) and calibrated_cutpoints/calib_long.csv. Runs in a few seconds.
#     python table_S12.py
# Writes to output/ess/sensitivity_kappa/: refit_by_country.csv, tableS12.csv, tableS12_rows.tex, text_numbers.txt.
# Estimates are the mean over the five fits of a country and standard errors the median over the five fits,
# with calibrated cutpoints, as in the main analysis.
from pathlib import Path
from statistics import NormalDist
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "output/ess/sensitivity_kappa"
Z = NormalDist().inv_cdf(0.975)
MODES = [("zero", "0"), ("double", "2"), ("times5", "5")]
SIX = ["G26", "G27", "G18", "G19", "gap", "corr"]
ITEMS = ["G18", "G19", "G26", "G27"]

def by_country(d):
    g = d[d.tag == "cal"].groupby(["country", "quantity"])
    assert (g.size() == 5).all()
    return pd.DataFrame(dict(est=g.estimate.mean(), se=g.se_rw.median()))

main = pd.read_csv(ROOT / "output/ess/calibrated_cutpoints/calib_long.csv")
t = by_country(main[main.offset == 0]).rename(columns=dict(est="main_est", se="main_se"))
for mode, k in MODES:
    r = by_country(pd.read_csv(OUT / f"{mode}_long.csv"))
    t[f"est_{k}"] = r.est; t[f"se_{k}"] = r.se
t = t.reset_index(); assert t.notna().all().all() and t.country.nunique() == 29
t.to_csv(OUT / "refit_by_country.csv", index=False, float_format="%.8g")

def q(name): return t[t.quantity == name].set_index("country")
def change(name, k): return q(name)[f"est_{k}"] - q(name).main_est
def excludes_zero(d, est, se): return d[est].abs() > Z * d[se]

# Table S12: mean over the 29 countries; "max_change" is the largest change from the main analysis in one country
rows = []
def line(label, name, scale):
    d = q(name)
    return [label, scale * d.main_est.mean()] + [v for k in ("0", "5") for v in (scale * d[f"est_{k}"].mean(), scale * change(name, k).abs().max())]
rows.append(line("G18, top incomes unfairly high (%)", "G18", 100)); rows.append(line("Income-group gap (pp)", "gap", 100))
g = q("gap")
rows.append(["Countries with a positive gap"] + [v for c in ("main_est", "est_0", "est_5") for v in (int((g[c] > 0).sum()), np.nan)][:-1])
rows.append(["Countries with gap interval excluding zero"] + [v for e, s in (("main_est", "main_se"), ("est_0", "se_0"), ("est_5", "se_5")) for v in (int(excludes_zero(g, e, s).sum()), np.nan)][:-1])
rows[-2].pop(2); rows[-1].pop(2)
for item in ("G18", "G27"): rows.append(line(f"S for {item} (pp)", item + "_S", 100))
tab = pd.DataFrame(rows, columns=["row", "main", "kappa_0", "max_change_0", "kappa_5", "max_change_5"])
tab.to_csv(OUT / "tableS12.csv", index=False, float_format="%.4f")
def num(v): return f"{v:.2f}".replace("-", "$-$")
with open(OUT / "tableS12_rows.tex", "w") as f:
    for r in tab.itertuples(index=False):
        if np.isnan(r.max_change_0): f.write(f"{r.row} & {int(r.main)} & {int(r.kappa_0)} & -- & {int(r.kappa_5)} & -- \\\\\n")
        else: f.write(f"{r.row} & {num(r.main)} & {num(r.kappa_0)} & {r.max_change_0:.2f} & {num(r.kappa_5)} & {r.max_change_5:.2f} \\\\\n".replace("%", "\\%"))

# numbers quoted in the text of D.10
L = ["Six quantities of Section 6.3 (G26, G27, G18, G19 in percentage points; gap in points; correlation):"]
for mode, k in MODES:
    L.append(f"  kappa x {k}: largest change " + ", ".join(f"{n} {(1 if n == 'corr' else 100) * change(n, k).abs().max():.3f} ({change(n, k).abs().idxmax()})" for n in SIX)
             + f"; largest change in standard errors of the main analysis {max((change(n, k).abs() / q(n).main_se).max() for n in SIX):.2f}")
for name in ("gap", "corr"):
    d = q(name); m = excludes_zero(d, "main_est", "main_se")
    L.append(f"{name}: positive in {int((d.main_est > 0).sum())} countries (main analysis), " + ", ".join(f"{int((d[f'est_{k}'] > 0).sum())} (kappa x {k})" for _, k in MODES)
             + f"; interval excludes zero in {int(m.sum())} (main analysis), " + ", ".join(f"{int(excludes_zero(d, f'est_{k}', f'se_{k}').sum())} (kappa x {k})" for _, k in MODES))
    for _, k in MODES:
        ch = d.index[m != excludes_zero(d, f"est_{k}", f"se_{k}")]
        if len(ch): L.append(f"  kappa x {k}: interval changes in " + ", ".join(f"{c} (estimate changes by {(1 if name == 'corr' else 100) * abs(change(name, k)[c]):.3f})" for c in ch))
L.append("Difference S between item nonrespondents and respondents (percentage points): mean over countries, largest change in one country")
for item in ITEMS:
    d = q(item + "_S")
    L.append(f"  {item}: main {100 * d.main_est.mean():.2f}; " + "; ".join(f"kappa x {k} {100 * d[f'est_{k}'].mean():.2f}, {100 * change(item + '_S', k).abs().max():.2f} ({change(item + '_S', k).abs().idxmax()})" for _, k in MODES))
data = pd.read_csv(ROOT / "data/ess/response_xcov_data.csv"); it = data[data.cntry == sorted(t.country.unique()).index("IT")]
L.append(f"Italy, respondents without an answer: G26 {int(it.sofrdst.isna().sum())}, G27 {int(it.sofrwrk.isna().sum())}")
(OUT / "text_numbers.txt").write_text("\n".join(L) + "\n"); print("\n".join(L)); print(tab.to_string(index=False))
