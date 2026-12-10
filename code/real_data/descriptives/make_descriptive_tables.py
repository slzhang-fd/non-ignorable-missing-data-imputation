"""Descriptive tables for the ESS analysis sample (Table 1, Table S3 and Table S4).

Reads ../response_xcov_data.csv (48,577 respondents) and writes
    table1_summary_statistics.csv   mean, SD and missing rate (%) of the 20
                                    modelled variables, on the questionnaire
                                    scales used in Table 1 of the paper
    tableS3_covariates.csv          mean and SD of the covariates
    tableS4_nonresponse_by_country.csv   sample size and nonresponse rate (%)
                                    per country for the same 20 variables

Conventions that reproduce the paper:
  - statistics are unweighted and use the observed values only;
  - continuous variables are stored divided by 10, so they are multiplied by 10;
  - for G14a (netifr) and G17a (occinfr), respondents for whom the question
    does not apply (netifrNA / occinfrNA = 1, stored as 0) are left out of the
    mean and SD, but they are not counted as missing;
  - household income (F41, hinctnta) is on the 0-9 scale; Table 1 of the
    paper prints its mean on the 1-10 scale (5.25 = 4.25 + 1).

Run from real_data/descriptives/:
    python3.11 make_descriptive_tables.py
"""
from pathlib import Path

import pandas as pd

DATA = Path("../response_xcov_data.csv")

# questionnaire number -> column, in the row order of Table 1
VARIABLES = [
    ("G1", "frprtpl"), ("G2", "gvintcz"), ("G3", "poltran"),
    ("G26", "sofrdst"), ("G27", "sofrwrk"), ("G28", "sofrpr"), ("G29", "sofrprv"),
    ("G30", "ppldsrv"), ("G31", "jstprev"), ("G32", "pcmpinj"),
    ("G4", "ifredu"), ("G6", "evfredu"), ("G5", "ifrjob"), ("G7", "evfrjob"),
    ("G14a", "netifr"), ("G17a", "occinfr"), ("G18", "topinfr"), ("G19", "btminfr"),
    ("G20", "wltdffr"), ("F41", "hinctnta"),
]
CONTINUOUS = {"ifredu", "evfredu", "ifrjob", "evfrjob", "netifr", "occinfr",
              "topinfr", "btminfr", "wltdffr", "hinctnta"}
NOT_APPLICABLE = {"netifr": "netifrNA", "occinfr": "occinfrNA"}
COUNTRIES = ["AT", "BE", "BG", "CH", "CY", "CZ", "DE", "DK", "EE", "ES", "FI", "FR",
             "GB", "HR", "HU", "IE", "IS", "IT", "LT", "LV", "ME", "NL", "NO", "PL",
             "PT", "RS", "SE", "SI", "SK"]


def main():
    df = pd.read_csv(DATA)
    n = len(df)
    rows = []
    for q, col in VARIABLES:
        x = df[col]
        if col in NOT_APPLICABLE:
            x = x[df[NOT_APPLICABLE[col]] == 0]
        scale = 10.0 if col in CONTINUOUS else 1.0
        rows.append({
            "question": q, "variable": col,
            "mean": scale * x.mean(), "sd": scale * x.std(ddof=1),
            "missing_rate_pct": 100.0 * df[col].isna().mean(),
        })
    t1 = pd.DataFrame(rows)
    t1.to_csv("table1_summary_statistics.csv", index=False, float_format="%.4f")

    cols = [c for _, c in VARIABLES]
    g = df.groupby("cntry")
    s4 = (100.0 * g[cols].apply(lambda d: d.isna().mean())).round(2)
    s4.insert(0, "N", g.size())
    s4.insert(0, "country", [COUNTRIES[int(i)] for i in s4.index])
    s4.to_csv("tableS4_nonresponse_by_country.csv", index=False, float_format="%.2f")

    # Table S3: covariates on the scales of the paper (1 = yes for the yes / no variables, 1 = female)
    x = df
    cov = pd.DataFrame({
        "Number of household members": 10 * x["hhmmb"] + 1,
        "Age (years)": 100 * x["agea"],
        "Highest level of education (ES-ISCED, 0-6)": 10 * x["eisced"],
        "Subjective general health (0 = very good, 4 = very bad)": 5 * x["health"],
        "Main activity in last 7 days is paid work": x["mnactic"],
        "Ever given birth to / fathered a child": 1 - x["bthcld"],
        "Sex (1 = female)": x["gndr"],
        "Ever lived with a spouse or partner": x["everpartner"],
        "Born in the country": 1 - x["brncntr"],
        "Own pay not applicable (netifrNA)": x["netifrNA"],
        "Pay in own occupation not applicable (occinfrNA)": x["occinfrNA"],
    })
    s3 = pd.DataFrame({"mean": cov.mean(), "sd": cov.std(ddof=1)}).rename_axis("covariate").reset_index()
    s3.to_csv("tableS3_covariates.csv", index=False, float_format="%.4f")

    print(f"N = {n}")
    print(s3.round(2).to_string(index=False))
    print(t1.round(2).to_string(index=False))
    print(s4.to_string(index=False))


if __name__ == "__main__":
    main()
