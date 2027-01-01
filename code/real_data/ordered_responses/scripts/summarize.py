"""Summarize one locked 10% holdout (five refits) and one complete 10-fold pass.

Scores are on the paper scales. Share levels use %, and signed errors
are predictions minus held-out values, in points or percentage points.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from design import ROOT,COLS,ITEMS
from validate import AUD,RESULTS,MODES,METS,PMETS,read,eq,health

FIELDS=["obs","imp","obs_uw","imp_uw","empirical","normal"]
KEY=["mode","country","item","metric"]


def units(q):
    a=q.copy()
    a["unit"]=np.where(a.metric=="mean","score","pp")
    for k in FIELDS:
        a.loc[a.metric!="mean",k]*=100
    a["error"]=a.imp-a.obs
    a["error_uw"]=a.imp_uw-a.obs_uw
    a["empirical_error"]=a.empirical-a.obs
    a["normal_error"]=a.normal-a.obs
    return a


def pool(q,split):
    # Aggregating held-out totals across folds restores within-country ESS weights.
    if split=="holdout":
        sub=q[q.fold==1].copy()
        assert len(sub)==29*2*5*6*4
        assert (sub.groupby(KEY).size()==5).all()
        q1=sub.groupby(KEY,as_index=False)[["n","sw","sw2"]+FIELDS].mean()
        q1["n"]=q1.n.astype(int)
    elif split=="crossfit":
        sub=q[q.rep==0].copy()
        assert len(sub)==29*2*10*6*4
        assert (sub.groupby(KEY).size()==10).all()
        sub[FIELDS]=sub[FIELDS].multiply(sub.sw,axis=0)
        q1=sub.groupby(KEY,as_index=False)[["n","sw","sw2"]+FIELDS].sum()
        q1[FIELDS]=q1[FIELDS].divide(q1.sw,axis=0)
    else:
        raise ValueError(split)
    q1["sample"]=split
    out=units(q1)
    return out[["sample"]+KEY+["unit","n"]+FIELDS+["error","error_uw","empirical_error","normal_error"]]


def metrics(vertices,keys):
    df=vertices.copy()
    df["ae"]=df.error.abs()
    df["e2"]=df.error**2
    df["under"]=df.error<0
    df["over"]=df.error>0
    groups=df.groupby(keys,sort=False)
    ans=groups.agg(
        countries=("country","nunique"),n=("n","sum"),obs=("obs","mean"),
        imp=("imp","mean"),error=("error","mean"),mae=("ae","mean"),
        rmse=("e2","mean"),minimum=("error","min"),maximum=("error","max"),
        below=("under","sum"),above=("over","sum"),median=("error","median"),
        error_uw=("error_uw","mean"),train_error=("empirical_error","mean"),
        normal_error=("normal_error","mean")).reset_index()
    ans.rmse=np.sqrt(ans.rmse)
    eq(ans.imp-ans.obs,ans.error)
    return ans


def pair_results(p):
    # First holdout: pool each fit's 20 replicates then take the mean of
    # the five fit-specific gaps and correlations. Combined folds: pool
    # the weighted sufficient statistics of disjoint held-out samples.
    by=["mode","country","anchor"]
    fields=[s+"_"+f for f in PMETS for s in ("obs","imp")]
    def calc(z):
        q=z.copy()
        for s in ("obs","imp"):
            r=q[[s+"_"+f for f in PMETS]].copy()
            r.columns=PMETS
            assert (r.lower>0).all() and (r.upper>0).all()
            q[s+"_gap"]=100*(r.joint_lower/r.lower-r.joint_upper/r.upper)
            q[s+"_cor"]=(r.xy-r.x*r.y)/np.sqrt((r.xx-r.x**2)*(r.yy-r.y**2))
        return q
    values=["obs_gap","imp_gap","obs_cor","imp_cor"]
    single=calc(p[p.fold==1]).groupby(by,as_index=False)[["n","n_both"]+values].mean()
    single["sample"]="holdout"
    cross=p[p.rep==0].copy()
    cross[fields]=cross[fields].multiply(cross.sw,axis=0)
    cross=cross.groupby(by,as_index=False)[["n","n_both","sw"]+fields].sum()
    cross[fields]=cross[fields].divide(cross.sw,axis=0)
    cross=calc(cross)
    cross["sample"]="crossfit"
    ans=pd.concat([single,cross],ignore_index=True)[["sample"]+by+["n","n_both"]+values]
    for col in ["n","n_both"]:
        ans[col]=ans[col].astype(int)
    for col in ["gap","cor"]:
        ans["error_"+col]=ans["imp_"+col]-ans["obs_"+col]
    cc=ROOT/"output/ess/figures"
    for key,file in [("gap","self_interest_gap_forest_cc_vs_mnar_low02_high_07.csv"),
                     ("cor","correlation_family_income_and_topinfr.csv")]:
        val=pd.read_csv(cc/file).set_index("country").cc_estimate
        chk=ans.loc[ans["sample"]=="crossfit"]
        eq(chk["obs_"+key],chk.country.map(val)*(100 if key=="gap" else 1),tol=1e-8)
    return ans


def compare(c):
    # Separate diagnostics: an observed-answer prediction error and the R2
    # predicted nonrespondent-minus-respondent contrast do not identify one another.
    d=pd.read_csv(ROOT/"output/ess/tables/nonresponse_decomposition_wide.csv").set_index('country')
    out=[]
    for item,m in [("G18","high"),("G19","low")]:
        a=c[(c.item==item)&(c.metric==m)].copy()
        a["r2_gap"]=100*a.country.map(d["selection_contrast_"+ITEMS[item]])
        for target,g in [("all29",a),("without_DK_IS",a[~a.country.isin(["DK","IS"])])]:
            for (sample,mode),b in g.groupby(["sample","mode"]):
                if sample=="crossfit":
                    eq(b.obs,100*b.country.map(d["mu_obs_"+ITEMS[item]]),tol=1e-8)
                out.append(dict(group=target,sample=sample,mode=mode,item=item,metric=m,
                    countries=len(b),n=b.n.sum(),obs=b.obs.mean(),imp=b.imp.mean(),
                    holdout_error=b.error.mean(),r2_gap=b.r2_gap.mean(),
                    corr_error_r2=b.error.corr(b.r2_gap),corr_error_normal=b.error.corr(b.normal_error),
                    normal_error=b.normal_error.mean(),empirical_error=b.empirical_error.mean()))
    return pd.DataFrame(out)


def save(q,name):
    assert np.isfinite(q.select_dtypes(include=np.number).to_numpy()).all(),name
    q.to_csv(RESULTS/(name+".csv"),index=False,float_format="%.10f")


def summarize():
    runs,q,p=read()
    health(runs)
    runs.to_csv(AUD/"fit_log.csv",index=False)
    # Regenerate the first-seed comparison from the primary archive so the
    # replay checks remain reproducible even in a fresh local directory.
    seed0=units(q[(q.fold==1)&(q.rep==0)])
    fields=["mode","item","metric","unit"]
    first=seed0[fields+["country","n","obs","imp","error","empirical","normal","error_uw"]]
    assert len(first)==2*29*6*4 and not first.duplicated(fields+["country"]).any()
    first.to_csv(AUD/"first_fit_country.csv",index=False,float_format="%.10f")
    metrics(seed0,fields).to_csv(AUD/"first_fit_summary.csv",index=False,float_format="%.10f")
    country=pd.concat([pool(q,"holdout"),pool(q,"crossfit")],ignore_index=True)
    summary=metrics(country,["sample","mode","item","metric","unit"])
    save(country,"country")
    save(summary,"summary")
    for part,sub,split in [("rep",q[q.fold==1],"fits"),("fold",q[q.rep==0],"folds")]:
        check=metrics(units(sub),[part,"mode","item","metric","unit"])
        save(check,split)
    pair=pair_results(p)
    save(pair,"pairs_country")
    pa=pair.groupby(["sample","mode","anchor"],as_index=False).agg(n=("n","sum"),
      n_both=("n_both","sum"),obs_gap=("obs_gap","mean"),imp_gap=("imp_gap","mean"),
      error_gap=("error_gap","mean"),mae_gap=("error_gap",lambda e:e.abs().mean()),
      obs_cor=("obs_cor","mean"),imp_cor=("imp_cor","mean"),error_cor=("error_cor","mean"),
      mae_cor=("error_cor",lambda e:e.abs().mean()))
    save(pa,"pairs")
    comp=compare(country)
    save(comp,"comparison_R2")
    g=country[(country.item=="G18")].pivot(index=["sample","mode","country","n"],
            columns="metric",values=["obs","imp","error"])
    g.columns=["_".join(col) for col in g.columns]
    g=g.reset_index()
    g["without_DK_IS"]=~g.country.isin(["DK","IS"])
    orig=pd.read_csv(ROOT/"output/ess/tables/nonresponse_decomposition_wide.csv").set_index("country")
    g["r2_nonresponse_gap_pp"]=100*g.country.map(orig.selection_contrast_topinfr)
    save(g,"G18")
    sel=summary[(summary["mode"]=="respondent")&summary.item.isin(["G18","G19","F41"])]
    print(sel[["sample","item","metric","n","obs","imp","error","mae","above","below"]].round(4).to_string(index=False))
    print(comp[comp.item=="G18"].round(4).to_string(index=False))
    print(pa.round(4).to_string(index=False))


if __name__=="__main__":
    summarize()
