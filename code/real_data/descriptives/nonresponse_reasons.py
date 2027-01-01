# Table S4 (Supplement D.2): refusals (R) and "don't know" answers (DK) for the five focal items, as unweighted
# percentages of the analysis sample in each country. The reason codes are read from the public ESS round 9
# file, edition 3.1, which is matched to the analysis sample person by person.
#     python nonresponse_reasons.py /path/to/ESS9e03_1.csv
# Output: output/ess/tables/tableS4_nonresponse_reasons.csv.
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code/real_data/design_and_information"))
import postprocess as pp

countries = sorted(pd.read_csv(sys.argv[1], usecols=["cntry"]).cntry.unique())
raw, _, _ = pp.align(ROOT, Path(sys.argv[1]), countries)
d = raw.loc[raw.keep]
items = {"G18": "topinfr", "G19": "btminfr", "G26": "sofrdst", "G27": "sofrwrk", "F41": "hinctnta"}
rows = []
for c, g in d.groupby("cntry"):
    r = dict(country=c, N=len(g))
    for code, name in items.items():
        unit = 11 if code == "F41" else 1
        r[code + "_R"] = 100 * (g[name] == 7 * unit).mean()
        r[code + "_DK"] = 100 * (g[name] == 8 * unit).mean()
    rows.append(r)
out = pd.DataFrame(rows)
out.to_csv(ROOT / "output/ess/tables/tableS4_nonresponse_reasons.csv", index=False, float_format="%.4f")
print(out.round(2).to_string(index=False))
