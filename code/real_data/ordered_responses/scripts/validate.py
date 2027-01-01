"""Audit aggregate outputs against independently reconstructed masks, truths and dimensions."""
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from design import HERE, COLS, SEED

AUD=HERE.parent/"checks"
RESULTS=HERE.parent/"results"
MODES=["respondent","standard"]
METS=["mean","low","middle","high"]
PMETS=["x","y","xx","yy","xy","lower","upper","joint_lower","joint_upper"]
KEY=["mode","country","fold","rep"]


def eq(a,b,tol=1e-10):
    a=np.array(a,dtype=float)
    b=np.array(b,dtype=float)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    assert np.max(np.abs(a-b))<=tol,(np.max(np.abs(a-b)),tol)


def read(path=AUD/"fits.jsonl.gz",full=True):
    masks=pd.read_csv(AUD/"masks.csv").set_index(["country","fold"])
    ref=pd.read_csv(AUD/"reference.csv")
    pref=pd.read_csv(AUD/"pairs_reference.csv")
    runs=[]
    figures=[]
    pairs=[]
    seen=set()
    with gzip.open(path,"rt") as fh:
        for line in fh:
            obj=json.loads(line)
            c=obj["country"]; f=obj["fold"]; r=obj["rep"]; mode=obj["mode"]
            assert mode in MODES and 1<=f<=10 and (0<=r<=4 if f==1 else r==0)
            key={k:obj[k] for k in KEY}
            row=tuple(key.values())
            assert row not in seen
            seen.add(row)
            src=masks.loc[(c,f)]
            for k in ("idx","k1","k2","n","mask_sha256"):
                assert obj[k]==src[k],(row,k)
            assert obj["mask_seed"]==SEED
            assert obj["fit_seed"]==obj["idx"]+r+1000*(f-1)
            assert (obj["adam"],obj["sa"],obj["chain"],obj["copies"])==(6000,3000,15000,20)
            stats={k:obj[k] for k in ("idx","k1","k2","n","fit_seed","copies","seconds")}
            for name,p in obj["kernels"].items():
                assert p["calls"]==24200 and p["checks"]==10 and p["max_abs_diff"]<1e-7
                stats[name+"_max_abs_diff"]=p["max_abs_diff"]
                stats[name+"_cleanup"]=p["nonfinite_before_original_cleanup"]
            runs.append({**key,**stats})
            assert set(obj["items"])==set(COLS)
            for item,q in obj["items"].items():
                assert q["n"]==src[item]
                assert q["obs"]["outside"]==0
                for t in ("obs","imp"):
                    a=q[t]
                    for suffix in ("","_uw"):
                        shares=[a[k+suffix] for k in ("low","middle","high")]
                        assert abs(sum(shares)-1)<1e-11 and min(shares)>=0
                for metric in METS:
                    figures.append(dict(**key,item=item,metric=metric,n=q["n"],sw=q["sw"],sw2=q["sw2"],
                        obs=q["obs"][metric],obs_uw=q["obs"][metric+"_uw"],imp=q["imp"][metric],
                        imp_uw=q["imp"][metric+"_uw"],sd_draw=q["imp"][metric+"_draw_sd"],
                        outside=q["imp"]["outside"]))
            for anchor,q in obj["pairs"].items():
                pairs.append(dict(**key,anchor=anchor,n=q["n"],sw=q["sw"],n_both=q["n_both"],
                    **{kind+"_"+k:q[kind][k] for kind in ("obs","imp") for k in PMETS}))
    runs=pd.DataFrame(runs).sort_values(KEY)
    items=pd.DataFrame(figures)
    pairs=pd.DataFrame(pairs)
    a=items.merge(ref,on=["country","fold","item","metric"],how="left",validate="many_to_one",
                  suffixes=("","_check"))
    for k in ("n","sw","sw2","obs","obs_uw"):
        eq(a[k],a.pop(k+"_check"))
    p=pairs.merge(pref,on=["country","fold","anchor"],how="left",validate="many_to_one",
                  suffixes=("","_check"))
    for k in ("n","sw","n_both"):
        eq(p[k],p.pop(k+"_check"))
    for k in PMETS:
        eq(p["obs_"+k],p.pop(k))
    for d in (a,p,runs):
        assert np.isfinite(d.select_dtypes(include=np.number).to_numpy()).all()
    assert len(a)==24*len(runs) and len(p)==2*len(runs)
    if full:
        assert len(runs)==812 and len(set(runs.country))==29
        assert all(runs.query("fold==1").groupby(["country","mode"]).size()==5)
        assert all(runs.query("rep==0").groupby(["country","mode"]).size()==10)
    return runs,a,p


def health(runs):
    e=runs.eta_cleanup.sum()
    x=runs.xi_cleanup.sum()
    a=(runs.n*runs.k1*24200).sum()
    b=(runs.n*runs.k2*24200).sum()
    mx=runs[["eta_max_abs_diff","xi_max_abs_diff"]].max().max()
    print(f"Verified {len(runs)} fits, {20*len(runs):,} imputations and {20*len(runs):,} kernel comparisons.")
    print(f"Maximum absolute difference from scalar updates {mx:.4g}")
    print(f"Original nonfinite replacement counts: eta {e}/{a}, xi {x}/{b}.")
    print(f"Per million eta coordinates {1e6*e/a:.4f}, max in one fit {(1e6*runs.eta_cleanup/(runs.n*runs.k1*24200)).max():.4f}.")
    print(runs.groupby(["mode","fold"]).size().unstack(fill_value=0))
    return mx


if __name__=="__main__":
    import argparse
    cli=argparse.ArgumentParser()
    cli.add_argument("--partial",action="store_true")
    opt=cli.parse_args()
    runs,a,p=read(full=not opt.partial)
    health(runs)
    if opt.partial:
        b=a[(a.fold==1)&(a.item=="G18")&(a.metric=="high")]
        c=b.groupby(["mode","country"],as_index=False)[["obs","imp"]].mean()
        c["error"]=100*(c.imp-c.obs)
        print(c.groupby("mode").error.agg(["size","mean","min","max"]))
    else:
        runs.to_csv(AUD/"fit_log.csv",index=False)
