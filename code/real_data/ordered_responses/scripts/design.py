"""R2 10% masking check. Masks are a function only of eligibility, country, item and seed."""
import hashlib
import os
from pathlib import Path
import re

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ["REPRO"]).resolve()
DATA = ROOT / "data" / "ess"
CODE = ROOT / "code"
SEED = 20261229
ITEMS = {"G18":"topinfr", "G19":"btminfr", "F41":"hinctnta",
         "G14a":"netifr", "G17a":"occinfr", "G20":"wltdffr"}
COLS = {"G18":7, "G19":8, "F41":0, "G14a":5, "G17a":6, "G20":9}
SHA = {
    "data/ess/post_weights.csv":"3c1268e87dc37c8f728676f32d5b74be82a8d7ee555b31851f5e7ce935dea358",
    "data/ess/response_xcov_data.csv":"4c2fc285b7ee55ee6682d5ac44afd9ffdf0026a01e1b4248f3ab81f4359320cb",
    "code/depend_funcs_ig_poly.py":"d941d461f8dfb90ebee916cccfdccdf200aa1d4eebb0ccfc0aa70260e68037f5",
    "code/pg_sampler.py":"6d61bf69cc1fd0c012e509ef9b5b08815f80311cd2061211cf032eba62989525",
    "code/depend_funcs.py":"2396c23af6a754735555a267d756adce82c58b6ffe8d9d5fe8642b2e7ce5fa9d",
    "code/real_data/admissible_aic/real_analysis_admissible.py":
        "f0ec130692f18f27fb09609366ea6ea507cf5ebbbb407ddffa5eff4cca5b24b7",
}


def check_files():
    for path, h in SHA.items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest() == h, path


def dimensions():
    """Use only the prespecified country dimensions, no fitted parameters."""
    text = (ROOT/"output/ess/dimension_selection/admissible_aic_per_country.txt").read_text()
    dims = {}
    for line in text.splitlines():
        m = re.match(r"^([A-Z]{2})  \(N = (\d+)\)", line)
        if m:
            country, n = m.groups()
        m = re.match(r"^\s+\((\d+),(\d+)\).*\+\s*$", line)
        if m:
            assert country not in dims
            dims[country] = (int(n), *map(int, m.groups()))
    assert len(dims)==29 and sum(row[0] for row in dims.values())==48577
    return dict(sorted(dims.items()))


def load():
    df = pd.read_csv(DATA/"response_xcov_data.csv")
    weights = pd.read_csv(DATA/"post_weights.csv")
    assert df.cntry.equals(weights.cntry)
    assert (weights.pspweights > 0).all() and np.isfinite(weights.pspweights).all()
    assert len(df)==48577 and df.shape[1]==32
    assert list(df.columns[-2:])==["netifrNA","occinfrNA"]
    for item,j in COLS.items():
        assert df.columns[1+j]==ITEMS[item]
    return df, weights.pspweights.to_numpy()


def setup(df, w, idx):
    dims = dimensions()
    country = list(dims)[idx]
    n, k1, k2 = dims[country]
    take = (df.cntry == idx).to_numpy()
    dd = df.loc[take].iloc[:,1:]
    y = dd.iloc[:,:20].to_numpy(dtype=np.float64,copy=True)
    cov = dd.iloc[:,20:-1].to_numpy(dtype=np.float64,copy=True)
    assert n==len(y) and cov.shape==(n,10) and np.isfinite(cov).all()
    folds = np.full(y.shape, -1, dtype=np.int8)
    for item, j in COLS.items():
        ok = np.isfinite(y[:,j])
        if item in ("G14a","G17a"):
            ok &= (dd[ITEMS[item]+"NA"].to_numpy()==0)
        ids = np.flatnonzero(ok)
        rng = np.random.default_rng(np.random.SeedSequence([SEED,idx,j]))
        ids = rng.permutation(ids)
        bounds = (np.arange(11)*len(ids)+5)//10
        for f in range(10):
            folds[ids[bounds[f]:bounds[f+1]],j] = f
        assert np.array_equal(folds[:,j]>=0, ok)
        assert np.sum(folds[:,j]==0)==(len(ids)+5)//10
        assert bounds[1]>0
    assert not np.isnan(y[folds>=0]).any()
    return country, k1, k2, y, cov, w[take].copy(), folds


def fingerprint(mask):
    return hashlib.sha256(mask.tobytes(order="C")).hexdigest()


if __name__=="__main__":
    check_files()
    df, w = load()
    rows = []
    for i in range(29):
        c,k1,k2,y,cov,wt,F = setup(df,w,i)
        for f in range(10):
            m = F==f
            rows.append(dict(country=c,idx=i,fold=f+1,n=len(y),k1=k1,k2=k2,mask_sha256=fingerprint(m),
                             **{item:int(m[:,j].sum()) for item,j in COLS.items()}))
    z=pd.DataFrame(rows)
    print(z.to_csv(index=False), end="")
