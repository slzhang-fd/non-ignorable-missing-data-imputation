# Table S7 (Supplement D.4): covariates by whether household income (F41) was reported. Survey-weighted means
# within each country, averaged over the 29 countries; the standard error of a country's difference treats the
# respondents as independent draws (weighted linearisation). Runs on a laptop.
#     python covariates_by_income_response.py
# Input : data/ess/response_xcov_data.csv, data/ess/post_weights.csv.
# Output: output/ess/tables/tableS7_covariates_by_income_response.csv.
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[3]
d = pd.read_csv(ROOT / "data/ess/response_xcov_data.csv")
w = pd.read_csv(ROOT / "data/ess/post_weights.csv").pspweights.to_numpy()
rows = {
    "Number of household members": 10 * d.hhmmb + 1,
    "Age (years)": 100 * d.agea,
    "Highest level of education (0-6)": 10 * d.eisced,
    "Subjective general health (0-4)": 5 * d.health,
    "Main activity is paid work (%)": 100 * d.mnactic,
    "Ever given birth to / fathered a child (%)": 100 * (1 - d.bthcld),
    "Female (%)": 100 * d.gndr,
    "Ever lived with a spouse or partner (%)": 100 * d.everpartner,
    "Born in the country (%)": 100 * (1 - d.brncntr),
    "G14a inapplicable (%)": 100 * d.netifrNA,
}
rep = d.hinctnta.notna().to_numpy()
out = []
for name, x in rows.items():
    x = x.to_numpy(); m1, m0, v = [], [], []
    for c in sorted(d.cntry.unique()):
        k = (d.cntry == c).to_numpy(); a = k & rep; b = k & ~rep
        ma, mb = np.average(x[a], weights=w[a]), np.average(x[b], weights=w[b])
        va = np.sum((w[a] * (x[a] - ma)) ** 2) / w[a].sum() ** 2
        vb = np.sum((w[b] * (x[b] - mb)) ** 2) / w[b].sum() ** 2
        m1.append(ma); m0.append(mb); v.append(va + vb)
    diff = np.array(m0) - np.array(m1); s = np.sign(diff.mean())
    out.append(dict(covariate=name, reported=np.mean(m1), not_reported=np.mean(m0), difference=diff.mean(),
                    se=np.sqrt(np.sum(v)) / len(v), countries_same_sign=int((np.sign(diff) == s).sum())))
out = pd.DataFrame(out)
dest = ROOT / "output/ess/tables/tableS7_covariates_by_income_response.csv"
out.to_csv(dest, index=False, float_format="%.6f")
print(f"n reported {rep.sum()}, not reported {(~rep).sum()}"); print(out.round(3).to_string(index=False))
