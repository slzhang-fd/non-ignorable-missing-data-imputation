"""Format the top-8 G18 complete-case distortion CSV as a LaTeX table.

Mirrors the manuscript table style:
  Country | Nonresponse rate (%) | mu_obs | mu_mis | mu_pop | cc_distortion (se)

Reads:  nonresponse_decomp_results/top8_g18_complete_case_distortions.csv
Writes: nonresponse_decomp_results/top8_g18_complete_case_distortions.tex
"""
from pathlib import Path
import pandas as pd

CC_TO_NAME = {
    "AT": "Austria", "BE": "Belgium", "BG": "Bulgaria", "CH": "Switzerland",
    "CY": "Cyprus", "CZ": "Czech Republic", "DE": "Germany", "DK": "Denmark",
    "EE": "Estonia", "ES": "Spain", "FI": "Finland", "FR": "France",
    "GB": "United Kingdom", "HR": "Croatia", "HU": "Hungary", "IE": "Ireland",
    "IS": "Iceland", "IT": "Italy", "LT": "Lithuania", "LV": "Latvia",
    "ME": "Montenegro", "NL": "Netherlands", "NO": "Norway", "PL": "Poland",
    "PT": "Portugal", "RS": "Serbia", "SE": "Sweden", "SI": "Slovenia",
    "SK": "Slovakia",
}

CSV = Path("nonresponse_decomp_results/top8_g18_complete_case_distortions.csv")
OUT = Path("nonresponse_decomp_results/top8_g18_complete_case_distortions.tex")

df = pd.read_csv(CSV).head(8)
rows = []
for _, r in df.iterrows():
    country = CC_TO_NAME.get(r["country"], r["country"])
    rate = r["missing_rate_pct"]
    mu_obs = r["mu_obs_pct"]
    mu_mis = r["mu_mis_pct"]
    mu_pop = r["mu_pop_pct"]
    d = r["cc_distortion_pctpt"]
    se = r["se_cc_distortion_pctpt"]
    # First row uses \hspace*{1em} to match the manuscript spacing
    leading = r"\hspace*{1em}" if len(rows) == 0 else ""
    rows.append(
        f"    {country:<13} & {rate:4.1f} & {mu_obs:4.1f} & {mu_mis:4.1f} & "
        f"{mu_pop:4.1f} & {leading}{d:.2f} ({se:.2f}) \\\\"
    )
body = "\n".join(rows)

tex = (
    r"\begin{table}[t]" + "\n"
    r"    \centering" + "\n"
    r"    \caption{Eight countries with the largest estimated nonresponse bias in the" + "\n"
    r"estimated proportion of people who believe that top incomes are unfairly high" + "\n"
    r"(survey item G18). The table shows the estimated nonresponse rate" + "\n"
    r"\(\hat r_{cj}\), the complete-case estimate \(\hat\mu^{obs}_{cj}\), the" + "\n"
    r"estimated proportion among nonrespondents \(\hat\mu^{mis}_{cj}\), the" + "\n"
    r"multiple-imputation population estimate \(\hat\mu^{pop}_{cj}\), and the" + "\n"
    r"estimated nonresponse bias" + "\n"
    r"\(\hat D_{cj}=\hat\mu^{pop}_{cj}-\hat\mu^{obs}_{cj}\).}" + "\n"
    r"    \label{tab:cc-distortion-g18}" + "\n"
    r"    \begin{tabular}{lrrrrr}" + "\n"
    r"    \toprule" + "\n"
    r"                & & \multicolumn{3}{c}{Estimated}        &                 \\" + "\n"
    r"            & Nonresponse   & \multicolumn{3}{c}{proportion (\%)}        &                 \\" + "\n"
    r"    \cmidrule(lr){3-5}" + "\n"
    r"    Country & rate (\%) & \hspace*{1em}$\hat\mu^{obs}_c$ & $\hat\mu^{mis}_c$ & $\hat\mu^{pop}_c$ & $\hat D_c$ (se) \\" + "\n"
    r"    \midrule" + "\n"
    f"{body}\n"
    r"    \bottomrule" + "\n"
    r"    \end{tabular}" + "\n"
    r"\end{table}" + "\n"
)

OUT.write_text(tex)
print(f"saved {OUT}")
print()
print(tex)
