"""Build the analysis files of the ESS application from the public ESS round 9 integrated file.

Input : ESS9e03_2.csv, the integrated file of ESS round 9, edition 3.2 (https://doi.org/10.21338/ess9e03_2),
        downloaded in CSV format from the ESS Data Portal (https://ess.sikt.no).
Output: response_xcov_data.csv  one row per respondent: country code, 20 response variables, 11 covariates
        post_weights.csv        country code and post-stratification weight (pspwght) of the same respondents

usage: python prepare_ess9.py path/to/ESS9e03_2.csv [output_folder]

The two output files used for the paper are included in this folder, so this script is needed only to check
them. Write to another folder (for example "rebuilt") to compare: the response file is reproduced byte for
byte, and the weights agree to 15 significant digits (the last printed digit can differ between platforms).

Respondents with a missing value in any covariate are removed (942 of 49,519), which leaves 48,577.
Refusal, "don't know" and "no answer" are treated as missing (NA) in the response variables.
The variables and the coding of the output are described in data_dictionary.md.
"""
import hashlib
import os
import sys

import numpy as np
import pandas as pd

# Response variables in the order used by the analysis code: 10 treated as continuous, then 10 ordinal.
CONTINUOUS = ["hinctnta", "ifredu", "ifrjob", "evfredu", "evfrjob", "netifr", "occinfr", "topinfr", "btminfr", "wltdffr"]
ORDINAL = ["gvintcz", "poltran", "sofrwrk", "sofrpr", "sofrprv", "frprtpl", "sofrdst", "ppldsrv", "jstprev", "pcmpinj"]
COVARIATES = ["hhmmb", "agea", "eisced", "health", "mnactic", "bthcld", "gndr", "everpartner", "brncntr", "netifrNA", "occinfrNA"]

# Valid codes of each variable in the ESS file; every other code (refusal, don't know, no answer, not applicable)
# becomes missing. Valid codes are replaced by their rank 1, 2, ... before rescaling.
VALID = {
    "hinctnta": range(1, 11),  # household income decile
    "ifredu": range(0, 11), "ifrjob": range(0, 11), "evfredu": range(0, 11), "evfrjob": range(0, 11),  # 0-10 scales
    "netifr": range(-4, 5), "occinfr": range(-4, 5), "topinfr": range(-4, 5), "btminfr": range(-4, 5),
    "wltdffr": range(-4, 5),  # -4 (unfairly low / small) to 4 (unfairly high / large)
    **{v: range(1, 6) for v in ORDINAL},  # five ordered categories
    "health": range(1, 6),
    "eisced": [0, 1, 2, 3, 4, 5, 6, 7, 55],  # 55 = "other", set to missing below
    "mnactic": range(1, 10),
    "bthcld": [1, 2], "gndr": [1, 2], "brncntr": [1, 2],
}

# Checksum of the response file used for the results in the paper.
MD5_RESPONSES = "72429c302674e601c21dea57c0e2304a"

def rank_of_valid(x, valid):
    """Rank (1, 2, ...) of each value among the valid codes; NaN for any other code."""
    return x.map({code: float(i + 1) for i, code in enumerate(valid)})


def fmt(x):
    """A number as R's write.csv prints it: up to 15 significant digits, NA for missing."""
    return "NA" if np.isnan(x) else "%.15g" % x


def write_csv(df, path):
    with open(path, "w", newline="\n") as f:
        f.write(",".join('"%s"' % c for c in df.columns) + "\n")
        for row in df.itertuples(index=False):
            f.write(",".join(fmt(v) for v in row) + "\n")


def main(ess_csv, out_dir="."):
    raw_vars = ["cntry", "pspwght", "hhmmb", "agea", "evlvptn", "evmar"] + list(VALID)
    ess = pd.read_csv(ess_csv, usecols=raw_vars, low_memory=False)

    d = pd.DataFrame({"cntry": ess["cntry"].astype("category").cat.codes.astype(float)})  # 0-28, alphabetical
    for v in CONTINUOUS + ORDINAL:
        d[v] = rank_of_valid(ess[v], VALID[v])

    # Covariates
    d["hhmmb"] = ess["hhmmb"].where(ess["hhmmb"] < 77).astype(float)  # household size; 77, 88, 99 missing
    d["agea"] = ess["agea"].where(ess["agea"] < 999).astype(float)  # age; 999 missing
    for v in ["eisced", "health", "mnactic", "bthcld", "gndr", "brncntr"]:
        d[v] = rank_of_valid(ess[v], VALID[v])
    # Ever lived with a partner or been married: yes if either is yes, no if evlvptn is no, otherwise missing.
    ever = pd.Series(np.nan, index=ess.index)
    ever[ess["evlvptn"] == 2] = 0.0
    ever[(ess["evlvptn"] == 1) | (ess["evmar"] == 1)] = 1.0
    d["everpartner"] = ever
    # Indicators of "not applicable" (code 6: no income from work) for the two questions on own pay.
    d["netifrNA"] = (ess["netifr"] == 6).astype(float)
    d["occinfrNA"] = (ess["occinfr"] == 6).astype(float)
    d = d[["cntry"] + CONTINUOUS + ORDINAL + COVARIATES].copy()

    # "Not applicable" on own pay is not a missing value to impute: it is set to the lowest category, and the
    # indicator above enters the model as a covariate.
    d.loc[d["netifrNA"] == 1, "netifr"] = 1.0
    d.loc[d["occinfrNA"] == 1, "occinfr"] = 1.0
    d.loc[d["eisced"] == 9, "eisced"] = np.nan  # education "other"
    d.loc[d["mnactic"] > 1, "mnactic"] = 0.0  # main activity: 1 = paid work, 0 = anything else

    # Rescaling
    d[CONTINUOUS] = (d[CONTINUOUS] - 1) / 10.0
    d["hhmmb"] = (d["hhmmb"] - 1.0) / 10.0
    d["agea"] = d["agea"] / 100.0
    d["eisced"] = (d["eisced"] - 2.0) / 10.0
    d["health"] = (d["health"] - 1.0) / 5.0
    d[ORDINAL] = d[ORDINAL] - 1  # categories 0-4
    for v in ["bthcld", "gndr", "brncntr"]:
        d[v] = d[v] - 1  # 0 = first category (yes / male), 1 = second (no / female)

    keep = d[COVARIATES].notna().all(axis=1)
    print("respondents: %d, removed for missing covariates: %d, kept: %d" % (len(d), (~keep).sum(), keep.sum()))

    os.makedirs(out_dir, exist_ok=True)
    write_csv(d[keep], os.path.join(out_dir, "response_xcov_data.csv"))
    # The weights used in the paper were read from the Stata version of the ESS file, which stores them in single
    # precision. Rounding the CSV values to single precision gives the same numbers (they differ below 2e-7).
    pspwght = ess.loc[keep, "pspwght"].astype(np.float32).astype(float)
    weights = pd.DataFrame({"cntry": d.loc[keep, "cntry"], "pspweights": pspwght})
    write_csv(weights, os.path.join(out_dir, "post_weights.csv"))

    # Checks against the files used for the results in the paper.
    with open(os.path.join(out_dir, "response_xcov_data.csv"), "rb") as f:
        same = hashlib.md5(f.read()).hexdigest() == MD5_RESPONSES
    print("response_xcov_data.csv: " + ("identical to" if same else "DIFFERS from") + " the file used in the paper")
    shipped = os.path.join(os.path.dirname(os.path.abspath(__file__)), "post_weights.csv")
    if os.path.abspath(out_dir) != os.path.dirname(shipped) and os.path.exists(shipped):
        gap = np.abs(pd.read_csv(shipped)["pspweights"].to_numpy() - pspwght.to_numpy()).max()
        print("post_weights.csv: largest difference from the file used in the paper = %.1e" % gap)

if __name__ == "__main__":
    main(*sys.argv[1:3])
