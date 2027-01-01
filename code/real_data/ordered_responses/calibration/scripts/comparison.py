"""Compare candidate solutions on matched holdouts and on the original sample."""
import argparse
import pandas as pd
import numpy as np
from solution_stats import (read,real_data,summarize_real,COLS,WD,ESS,
                           RESULTS,CHECK,METRICS,pair_stats)


def verify_sources(data):
    src=pd.read_csv(WD.parent/"checks/masks.csv").set_index(["country","fold"])
    for d in data:
        if d["method"]=="archive":
            assert "pair_fit_mean" in d
            continue
        c=d["country"]
        ref=src.loc[(c,max(d["fold"],1))]
        assert d["k1"]==ref.k1 and d["k2"]==ref.k2 and ref.n==d["n"]
        assert d["copies"]==20 and d["seed"]==ref.idx+d["rep"]+max(d["fold"]-1,0)*1000
        if d["fold"]!=0:
            assert d["mask_sha256"]==ref.mask_sha256
            for item in COLS:
                assert d["scored"]["items"][item]["n"]==ref[item]
    audit=[]
    for d in data:
        r={k:d[k] for k in ("method","country","n","k1","k2")}
        r.update(fold=d.get("fold",0),rep=d.get("rep",-1))
        r["max_cdf_error"]=d.get("max_cdf_error",max((x["max_cdf_error"] for x in d.get("cuts",{}).values()),default=0))
        r["max_base_diff"]=d.get("max_original_error",0.)
        r["ordinal_logprob_diff"]=d.get("model_checks",{}).get("max_logprob_diff",0.)
        r["ordinal_grad_diff"]=d.get("model_checks",{}).get("max_ordinal_grad_diff",0.)
        k=d.get("kernels",d.get("model_checks",{}).get("kernels",{}))
        r["max_kernel_diff"]=max((b["max_abs_diff"] for b in k.values()),default=0.)
        r["eta_cleanup"]=k.get("eta",{}).get("nonfinite_before_original_cleanup",0)
        audit.append(r)
    return pd.DataFrame(audit)


def make_validation(data):
    rows=[]
    pairs=[]
    f0=pd.read_csv(WD.parent/"checks/reference.csv").set_index(["country","item","metric","fold"])
    p0=pd.read_csv(WD.parent/"checks/pairs_reference.csv").set_index(["country","anchor","fold"])
    for d in data:
        f=d.get("fold",0)
        if f==0: continue
        c=d["country"]
        sources=[(d["method"],d["scored"])]
        if d["method"]=="calibrated":
            sources.append(("raw",d["unchanged"]))
        for method,block in sources:
            identity=dict(country=c,method=method,rep=d["rep"],fold=f)
            for item,v in block["items"].items():
                for label in METRICS:
                    mult=1 if label=="mean" else 100
                    a=v["obs"][label]*mult
                    b=v["imp"][label]*mult
                    ref=f0.loc[(c,item,label,f)]
                    assert v["n"]==ref.n and abs(a-ref.obs*mult)<1.e-9
                    rows.append(dict(**identity,item=item,metric=label,unit="score" if mult==1 else "pp",
                                n=v["n"],obs=a,imp=b,error=b-a,ae=abs(b-a),
                                error_uw=mult*(v["imp"][label+"_uw"]-v["obs"][label+"_uw"]),
                                empirical_error=mult*ref.empirical-a))
            for anchor,v in block["pairs"].items():
                prior=p0.loc[(c,anchor,f)]
                assert v["n"]==prior.n
                target=pair_stats(v["obs"])
                estimate=pair_stats(v["imp"])
                check=pair_stats(prior)
                for k in ("low_group","high_group","gap","rho"):
                    assert abs(target[k]-check[k])<1.e-9
                    pairs.append(dict(**identity,anchor=anchor,n=v["n"],metric=k,obs=target[k],imp=estimate[k],
                                      error=estimate[k]-target[k],ae=abs(estimate[k]-target[k])))
    return pd.DataFrame(rows),pd.DataFrame(pairs)


def aggregate(q,by):
    q=q.copy()
    q["above"]=q.error>0
    q["e2"]=q.error**2
    spec=dict(countries=("country","nunique"),n=("n","sum"),obs=("obs","mean"),
              imp=("imp","mean"),error=("error","mean"),mae=("ae","mean"),rmse=("e2","mean"),
              min_error=("error","min"),max_error=("error","max"),above=("above","sum"))
    if "error_uw" in q.columns:spec.update(error_uw=("error_uw","mean"),empirical_error=("empirical_error","mean"))
    out=q.groupby(["method","fold","rep"]+by,as_index=False).agg(**spec)
    out.rmse=np.sqrt(out.rmse)
    return out


def write(q,file):
    assert np.isfinite(q.select_dtypes(include=np.number).to_numpy()).all()
    q.to_csv(RESULTS/(file+".csv"),index=False,float_format="%.10f")


def make(complete=True):
    data=read()
    audit=verify_sources(data)
    print(audit.groupby(["method","fold","rep"]).country.nunique().to_string())
    q,means=real_data(data)
    main=summarize_real(q,means)
    if len(means)==29:
        print("Original score S",means.G18_mean_S.mean(),"D",means.G18_mean_D.mean())
        print(main.loc[main.group=="all29",["method","nfits","S18","S18_positive","D18","G18_mean_S","G18_mean_abs_from_R2","G18_max_abs_from_R2","G18_r_country","gap_mi","positive_gaps","corr_mi"]].round(4).to_string(index=False))
    a,p=make_validation(data)
    if not len(a): return
    j=a[(a.fold==1)&(a.rep==0)].groupby("country").method.nunique()
    common=list(j[j==3].index)
    v=aggregate(a,["item","metric","unit"])
    vp=aggregate(p,["anchor","metric"])
    if common:
        z=aggregate(a[a.country.isin(common)],["item","metric","unit"])
        print("Matched 10% holdout, first seed",len(common),"countries")
        print(z[(z.fold==1)&(z.rep==0)&( ((z.item=="G18")&z.metric.isin(["high","middle","mean"])) |
                             ((z.item=="G19")&(z.metric=="low")) | ((z.item=="F41")&z.metric.isin(["high","low"])) )][
                ["method","item","metric","n","obs","imp","error","mae","above"]].round(3).to_string(index=False))
        y=aggregate(p[p.country.isin(common)],["anchor","metric"])
        print(y[(y.fold==1)&(y.rep==0)&(y.metric.isin(["gap","rho"]))][
                ["method","anchor","metric","n","obs","imp","error","mae"]].round(3).to_string(index=False))
    if not complete:return
    assert len(common)==29 and len(means)==29
    assert len(q)==29*3 and q.groupby("method").country.nunique().min()==29
    assert all(v.countries==29) and all(vp.countries==29)
    assert not q.duplicated(["method","country"]).any()
    assert not a.duplicated(["method","country","rep","fold","item","metric"]).any()
    for k in ("G18_high_observed","G18_mean_observed","G19_low_observed","gap_cc","rho_cc"):
        assert q.groupby("country")[k].agg(lambda r: r.max()-r.min()).max()<1.e-8
    for k in ("G18_high","G19_low","G18_mean","F41_low","F41_high"):
        np.testing.assert_allclose(q[k+"_D"],q[k+"_S"]*q[k.split("_")[0]+"_r"],atol=1e-9)
    ff=pd.read_csv(WD.parent/"checks/first_fit_country.csv").query("mode=='respondent'")
    chk=a[(a.method=="raw")&(a.fold==1)&(a.rep==0)].merge(ff,on=["country","item","metric"],validate="one_to_one")
    assert len(chk)==29*6*4
    np.testing.assert_allclose(chk["imp_x"],chk["imp_y"],atol=1e-8,rtol=0)
    write(a,"validation_country");write(v,"validation");write(p,"holdout_pairs_country");write(vp,"holdout_pairs")
    write(q,"application_country");write(main,"application")
    write(means,"G18_unrounded")
    for part,filename in ((v,"first_comparison"),(a,"first_comparison_country"),
                          (vp,"first_comparison_groups"),(q,"original_and_calibrated")):
        write(part[part.method!="ordinal"],filename)
    audit.to_csv(CHECK/"model_checks.csv",index=False)
    print("All cross-checks passed.")


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("--partial",action="store_true")
    o=arg.parse_args()
    make(not o.partial)
