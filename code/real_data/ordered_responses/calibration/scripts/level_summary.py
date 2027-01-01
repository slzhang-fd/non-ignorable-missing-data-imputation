"""Check option-level scores against R2, frozen masks and grouped validation."""
import json,gzip
from pathlib import Path
import numpy as np
import pandas as pd
from solution_stats import WD,RESULTS,CHECK
from design import load,setup,COLS

def equal(a,b):
    np.testing.assert_allclose(a,b,atol=1e-8,rtol=0)


def main():
    with gzip.open(CHECK/"options.json.gz","rt") as fp:
        block=json.load(fp)
    d=pd.DataFrame(block["countries"])
    lev=pd.DataFrame(block["levels"])
    assert len(lev)==3*(9*5+10) and len(d)==29*6*3
    assert not lev.duplicated(["method","item","option"]).any()
    assert not d.duplicated(["method","item","country"]).any()
    assert d.maxdiff.max()<1.e-9 and d.n.min()>0
    assert d.tv.between(0,100).all() and d.rps.between(0,1).all()
    masks=pd.read_csv(WD.parent/"checks/masks.csv").query("fold==1").set_index("country")
    assert (d.country.map(masks.mask_sha256)==d.mask_sha256).all()
    assert set(lev.method)==set(d.method)=={"nearest","calibrated","ordinal"}
    shared=pd.read_csv(RESULTS/"validation_country.csv").replace({"method":{"raw":"nearest"}})
    for metric in ("low","middle","high"):
        v=shared[shared.metric==metric]
        z=d.merge(v,how="inner",on=["method","country","item","n"],validate="one_to_one")
        assert len(z)==len(d)
        for t in ["obs","imp"]:
            equal(z[t+"_"+metric],z[t])
    data,weights=load()
    raw={it:[] for it in COLS}
    for i in range(29):
        c,_,_,y,_,w,F=setup(data,weights,i)
        for item,j in COLS.items():
            k=10 if item=="F41" else 9
            def p(use):
                return 100*np.bincount(np.rint(10*y[use,j]).astype(int),weights=w[use],minlength=k)/w[use].sum()
            held=F[:,j]==0
            kept=F[:,j]>0
            a=p(held)
            tr=p(kept)
            raw[item].append([a,tr])
            vals=d[(d.country==c)&(d.item==item)]
            assert len(vals)==3 and (vals.n==held.sum()).all()
            equal(vals.tv_train,abs(a-tr).sum()/2.)
            target=10*y[held,j,None]<=np.arange(k-1)[None,:]
            train_score=np.average(((tr.cumsum()[:-1]/100.-target)**2).mean(1),weights=w[held])
            equal(vals.train_rps,train_score)
    for (item,method),x in lev.groupby(["item","method"]):
        p=x.sort_values("option")
        a,t=np.mean(raw[item],axis=0)
        equal(a,p.obs);equal(t,p.train)
        equal(p.imp.sum(),100.)
        assert np.array_equal(p.option.to_numpy(),np.arange(len(a)))
        g=d[(d.method==method)&(d.item==item)]
        assert len(g)==29
        l,h=(3,7) if item=="F41" else (4,5)
        for k,cols in (("low",slice(None,l)),("middle",slice(l,h)),("high",slice(h,None))):
            equal(p.iloc[cols].imp.sum(),g["imp_"+k].mean())
    lev["error"]=lev.imp-lev.obs
    lev["ae"]=lev.error.abs()
    lev["train_error"]=lev.train-lev.obs
    summary=d.groupby(["item","method"],as_index=False).agg(countries=("country","nunique"),n=("n","sum"),
         tv=("tv","mean"),median_tv=("tv","median"),max_tv=("tv","max"),
         mean_largest_error=("max_pp","mean"),rps=("rps","mean"),train_tv=("tv_train","mean"),
         train_rps=("train_rps","mean"))
    table=lev.groupby(["item","method"],as_index=False).agg(tv_mean_distribution=("ae",lambda x:x.sum()/2),
          worst_mean_abs=("ae","max"))
    summary=summary.merge(table,on=["item","method"],validate="one_to_one")
    assert all(summary.tv_mean_distribution<=summary.tv+1e-8)
    comp=lev.pivot(index=["item","option"],columns="method",values="imp").reset_index()
    comp=comp.merge(lev[lev.method=="nearest"][["item","option","obs","train"]],on=["item","option"],validate="one_to_one")
    for method in ["nearest","calibrated","ordinal","train"]:
        comp[method+"_error"]=comp[method]-comp.obs
    comp=comp[["item","option","obs","nearest","calibrated","ordinal","train","nearest_error","calibrated_error","ordinal_error","train_error"]]
    for t,name in [(comp,"options"),(summary,"options_summary"),(d.drop(columns=["mask_sha256"]),"options_country")]:
        assert np.isfinite(t.select_dtypes(include=np.number)).all().all()
        t.to_csv(RESULTS/(name+".csv"),index=False,float_format="%.10f")
    print("Verified 29 countries and all 55 options. Max difference from original run",d.maxdiff.max())
    print(summary[["item","method","tv","median_tv","train_tv","rps","train_rps","tv_mean_distribution","worst_mean_abs"]].round(5).to_string(index=False))
    print(comp[comp.item=="G18"].iloc[:,:7].round(3).to_string(index=False))

if __name__=="__main__":
    main()
