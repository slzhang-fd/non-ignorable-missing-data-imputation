"""Check original estimates and compare fixed cutoffs on identical held-out answers."""
import argparse
import gzip,json,os
from pathlib import Path
import numpy as np
import pandas as pd

DIR=Path(__file__).resolve().parents[1]
CHECK=DIR/"checks"
OUT=DIR/"results"
R2=Path(os.environ["REPRO"]).resolve()/"output/ess"
BASE=DIR.parent/"checks"


def read():
    with gzip.open(CHECK/"cutoffs.jsonl.gz","rt") as f:
        d=[json.loads(row) for row in f]
    return d


def save(frame,name):
    assert np.isfinite(frame.select_dtypes(include=np.number).to_numpy()).all()
    frame.to_csv(OUT/(name+".csv"),index=False,float_format="%.10f")


def application(d):
    rows=[{"country":s["country"],"event":k,**v} for s in d if "fold" not in s for k,v in s["items"].items()]
    r=pd.DataFrame(rows)
    check=pd.read_csv(R2/"tables/nonresponse_decomposition_wide.csv").set_index("country")
    g=pd.DataFrame([{k:s[k] for k in ["country","gap_R2","gap_5","S5_fit_min","S5_fit_max"]}
                        for s in d if "fold" not in s]).set_index("country")
    assert len(g)==29 and len(r)==29*9 and g.index.is_unique
    q=pd.read_csv(R2/"figures/self_interest_gap_forest_cc_vs_mnar_low02_high_07.csv").set_index("country")
    np.testing.assert_allclose(g.gap_R2,100*q.loc[g.index,"mi_estimate"],atol=1e-8,rtol=0)
    for key,it in [("G18_high_4p5","topinfr"),("G19_low_3p5","btminfr")]:
        sub=r[r.event==key].set_index("country")
        for a,b in [("obs","mu_obs"),("missing","mu_mis"),("all","mu_pop"),("S","selection_contrast"),("D","cc_distortion")]:
            np.testing.assert_allclose(sub[a],100*check.loc[sub.index,b+"_"+it],atol=1e-8,rtol=0)
    wide=r.pivot(index="country",columns="event",values=["S","D","obs","all","missing"])
    for col in ("G18_high_4p5","G18_high_5","G19_low_3p5","G19_low_3","G19_low_5"):
        for a in ["obs","missing","all","S","D"]:
            g[col+"_"+a]=wide[(a,col)]
    g["G18_imputed_4p5_to_5"]=g.G18_high_4p5_missing-g.G18_high_5_missing
    assert (g.G18_imputed_4p5_to_5>=0).all()
    z=r.groupby("event",as_index=False).agg(countries=("country","size"),obs=("obs","mean"),
        missing=("missing","mean"),all=("all","mean"),S=("S","mean"),median_S=("S","median"),
        n_positive=("S",lambda x:(x>0).sum()),D=("D","mean"),min_S=("S","min"),max_S=("S","max"))
    return z,g.reset_index(),r


def heldout(d,partial):
    names={"G18_high":"high","G18_fair":"middle","G19_low":"low"}
    masks=pd.read_csv(BASE/"masks.csv").set_index(["country","fold"])
    ref=pd.read_csv(BASE/"reference.csv").set_index(["country","fold","item","metric"])
    a=[]
    paired=[]
    for line in d:
        if "fold" not in line: continue
        c=line["country"]
        f=line["fold"]
        assert line["rep"]==0 and line["mode"]=="respondent"
        assert masks.loc[(c,f),"mask_sha256"]==line["mask_sha256"]
        assert line["max_cdf_error"]<1e-7
        for key,x in line["items"].items():
            item=key[:3]
            metric=names["_".join(key.split("_")[:2])]
            test=ref.loc[(c,f,item,metric)]
            assert test.n==x["n"] and abs(100*test.obs-x["obs"])<1e-9 and abs(test.sw-x["sw"])<1e-9
            a.append(dict(country=c,fold=f,event=key,**x))
        for anchor,v in line["pairs"].items():
            for method in ("truth","R2","fixed5","calibrated"):
                l,h,lj,hj=v[method]
                paired.append(dict(country=c,fold=f,anchor=anchor,method=method,n=v["n"],sw=v["sw"],
                              l=l,h=h,lj=lj,hj=hj))
    if not a: return None
    a=pd.DataFrame(a)
    paired=pd.DataFrame(paired)
    assert not a.duplicated(["country","fold","event"]).any()
    if a.loc[a.fold==1,"country"].nunique()==29:
        matched=pd.read_csv(DIR.parent/"calibration/results/validation_country.csv")
        for method,events in [
            ("raw",["G18_high_4p5","G18_fair_R2","G19_low_3p5"]),
            ("calibrated",["G18_high_cal","G18_fair_cal","G19_low_cal"])]:
            for name in events:
                term,kind,rule=name.split("_")
                b=matched[(matched.method==method)&(matched.fold==1)&(matched.rep==0)&
                          (matched.item==term)&(matched.metric==names[term+"_"+kind])]
                check=b.merge(a[(a.event==name)&(a.fold==1)],on=["country","fold"],validate="one_to_one")
                assert len(check)==29
                np.testing.assert_allclose(check.imp_x,check.imp_y,atol=1.e-8,rtol=0)
    if not partial:
        assert len(a)==290*12 and len(paired)==290*2*4
        # Direct calculation on the raw draws recovers the same 10-fold estimates.
        import sys
        sys.path.insert(0,str(DIR.parent/"scripts"))
        from validate import read as main_read
        _,raw,_=main_read()
        for name,item,metric in [("G18_high_4p5","G18","high"),("G18_fair_R2","G18","middle"),("G19_low_3p5","G19","low")]:
            b=raw[(raw["mode"]=="respondent")&(raw.rep==0)&(raw.item==item)&(raw.metric==metric)]
            check=b.merge(a[a.event==name],on=["country","fold"],validate="one_to_one")
            assert len(check)==290
            np.testing.assert_allclose(100*check.imp_x,check.imp_y,atol=1.e-8,rtol=0)
    return a,paired


def combine(x,keys,metrics,subset,sample):
    a=x[x.fold.isin(subset)].copy()
    a[metrics]=a[metrics].multiply(a.sw,axis=0)
    agg=a.groupby(["country"]+keys,as_index=False)[["sw","n"]+metrics].sum()
    agg[metrics]=agg[metrics].divide(agg.sw,axis=0)
    agg["sample"]=sample
    return agg


def summ(t,by):
    z=t.assign(ae=t.error.abs(),sq=t.error**2)
    v=z.groupby(by,as_index=False).agg(countries=("country","size"),n=("n","sum"),
        obs=("obs","mean"),imp=("imp","mean"),error=("error","mean"),mae=("ae","mean"),
        rmse=("sq","mean"),min_error=("error","min"),max_error=("error","max"),
        above=("error",lambda x:(x>0).sum()))
    v.rmse=v.rmse**.5
    return v


def fold_diagnostics(a,pooled):
    # Average country-by-fold error retains validation noise within each split.
    # In particular, successive validation errors can cancel in a pooled mean.
    base=pd.read_csv(BASE/"reference.csv")
    k=["country","fold","item","metric"]
    records=a.copy()
    records["item"]=records.event.str[:3]
    records["metric"]=records.event.str.split("_").str[1].replace({"fair":"middle"})
    q=records.merge(base[k+["empirical","n"]],on=k+["n"],validate="many_to_one")
    assert len(q)==len(a)==290*12
    q["train_error"]=100*q.empirical-q.obs
    q["train_ae"]=q.train_error.abs()
    q["ae"]=q.error.abs()
    spec=["G18_high_4p5","G18_high_5","G18_high_cal","G18_fair_R2","G18_fair_3_5",
          "G18_fair_cal","G19_low_3p5","G19_low_3","G19_low_cal"]
    q=q[q.event.isin(spec)].copy()
    estimates=q.groupby("event").agg(splits=("error","size"),mean_fold_error=("error","mean"),
        mean_fold_mae=("ae","mean"),median_country_fold_ae=("ae","median"),
        train_mean_fold_mae=("train_ae","mean"))
    fold_stats=summ(q,["event","fold"])
    ranges=fold_stats.groupby("event").agg(min_fold_error=("error","min"),max_fold_error=("error","max"),
         min_fold_mae=("mae","min"),max_fold_mae=("mae","max"))
    assert (estimates.splits==290).all() and (fold_stats.countries==29).all()
    np.testing.assert_allclose(estimates.mean_fold_mae,fold_stats.groupby("event").mae.mean(),
                               atol=1.e-10,rtol=0)
    per=pooled[pooled["sample"]=="crossfit"].set_index("event").loc[spec,["error","mae"]]
    out=estimates.join(ranges).join(per.add_prefix("combined_")).loc[spec].reset_index()
    save(out,"fold_diagnostics")
    print(out[["event","mean_fold_mae","train_mean_fold_mae","combined_mae"]].round(3).to_string(index=False))


def run(partial=False):
    d=read()
    z,g,r=application(d)
    save(z,"application");save(g,"application_country");save(r,"application_details")
    print(z[["event","obs","missing","S","n_positive","D"]].round(3).to_string(index=False))
    tmp=heldout(d,partial)
    if tmp is None:return
    a,p=tmp
    a["error"]=a.imp-a.obs
    print("Countries with all scenarios per fold",a.groupby("fold").country.nunique().to_dict())
    specs=[([1],"holdout"),(range(1,11),"crossfit"),(range(3,11),"folds3to10")]
    if partial:
        specs=[(s,name) for s,name in specs if a[a.fold.isin(s)].shape[0]==len(s)*29*12]
        if not specs:return
    country=pd.concat([combine(a,["event"],["obs","imp"],s,name) for s,name in specs],ignore_index=True)
    country["error"]=country.imp-country.obs
    summary=summ(country,["sample","event"])
    pair=pd.concat([combine(p,["anchor","method"],["l","h","lj","hj"],s,name) for s,name in specs])
    pair["gap"]=100*(pair.lj/pair.l-pair.hj/pair.h)
    ix=["sample","country","anchor","n"]
    pr=pair.pivot(index=ix,columns="method",values="gap").reset_index()
    assert len(pr)==len(specs)*29*2
    gaps=pr.groupby(["sample","anchor"],as_index=False)[["truth","R2","fixed5","calibrated"]].mean()
    other=pd.read_csv(DIR.parent/"calibration/results/holdout_pairs_country.csv")
    for method,col in [("raw","R2"),("calibrated","calibrated")]:
        sub=other[(other.method==method)&(other.metric=="gap")]
        check=pr[pr["sample"]=="holdout"].merge(sub,on=["country","anchor","n"],validate="one_to_one")
        assert len(check)==58
        np.testing.assert_allclose(check.truth,check.obs,atol=1.e-8,rtol=0)
        np.testing.assert_allclose(check[col],check.imp,atol=1.e-8,rtol=0)
    save(summary[summary["sample"]=="holdout"],"first_validation")
    save(gaps[gaps["sample"]=="holdout"],"first_gap")
    print(summary.loc[summary.event.isin(["G18_high_4p5","G18_high_5","G18_high_cal","G19_low_3p5","G19_low_3","G19_low_5","G19_low_cal"]),
         ["sample","event","n","obs","imp","error","mae","min_error","max_error"]].round(3).to_string(index=False))
    if not partial:
        fold_diagnostics(a,summary)
        save(summary,"validation");save(country,"validation_country");save(summ(a,["fold","event"]),"folds")
        save(pr,"gap_country"); save(gaps,"gap")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--partial",action="store_true")
    run(p.parse_args().partial)
