# Table 2, Panel A: observed answers of respondents who reported household income (F41) and of those who did not.
# Uses the two ESS analysis files in data/ess only. Runs on a laptop in a few seconds.
#     python table2_panelA.py
# Per country: survey-weighted means in the two groups and their difference; the table reports averages over the
# 29 countries, the standard error of the average difference and the number of countries with a difference of
# the sign of the average. Writes output/ess/calibrated_cutpoints/table2_panelA.csv and table2_panelA_by_country.csv.
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "output/ess/calibrated_cutpoints"; OUT.mkdir(parents=True, exist_ok=True)
d = pd.read_csv(ROOT / "data/ess/response_xcov_data.csv")
w = pd.read_csv(ROOT / "data/ess/post_weights.csv")
assert d.cntry.equals(w.cntry)
d["w"] = w.pspweights
NAMES = ["AT", "BE", "BG", "CH", "CY", "CZ", "DE", "DK", "EE", "ES", "FI", "FR", "GB", "HR", "HU", "IE", "IS", "IT", "LT", "LV",
         "ME", "NL", "NO", "PL", "PT", "RS", "SE", "SI", "SK"]
# scores are stored divided by ten: G18 unfairly high = 5 to 8, G19 unfairly low = 0 to 3; G26, G27 agree = first two categories
ROWS = {"Did not answer G18 (%)": lambda x: 100.0 * x.topinfr.isna(),
        "Did not answer G19 (%)": lambda x: 100.0 * x.btminfr.isna(),
        "G18, top incomes unfairly high (%)": lambda x: (100.0 * (x.topinfr > .45)).where(x.topinfr.notna()),
        "G19, bottom incomes unfairly low (%)": lambda x: (100.0 * (x.btminfr < .35)).where(x.btminfr.notna()),
        "G26, agree with equality (%)": lambda x: (100.0 * (x.sofrdst < 1.5)).where(x.sofrdst.notna()),
        "G27, agree with equity (%)": lambda x: (100.0 * (x.sofrwrk < 1.5)).where(x.sofrwrk.notna())}


def wmean(v, wt):
    m = float(np.sum(v * wt) / np.sum(wt))
    return m, float(np.sum((wt * (v - m)) ** 2) / np.sum(wt) ** 2)


per = []
for label, fn in ROWS.items():
    v = fn(d)
    for c in range(29):
        k = (d.cntry == c) & v.notna()
        rep = k & d.hinctnta.notna(); non = k & d.hinctnta.isna()
        m0, v0 = wmean(v[rep].to_numpy(), d.w[rep].to_numpy()); m1, v1 = wmean(v[non].to_numpy(), d.w[non].to_numpy())
        per.append(dict(variable=label, country=NAMES[c], reported=m0, not_reported=m1, difference=m1 - m0, se=np.sqrt(v0 + v1),
                        n_reported=int(rep.sum()), n_not_reported=int(non.sum())))
per = pd.DataFrame(per)
tab = []
for label, g in per.groupby("variable", sort=False):
    md = g.difference.mean()
    tab.append(dict(variable=label, reported=g.reported.mean(), not_reported=g.not_reported.mean(), difference=md,
                    se_difference=np.sqrt((g.se ** 2).sum()) / len(g), countries_same_sign=int((np.sign(g.difference) == np.sign(md)).sum())))
tab = pd.DataFrame(tab)
per.to_csv(OUT / "table2_panelA_by_country.csv", index=False, float_format="%.6f")
tab.to_csv(OUT / "table2_panelA.csv", index=False, float_format="%.4f")
print(tab.round(2).to_string(index=False))
