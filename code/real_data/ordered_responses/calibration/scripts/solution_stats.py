"""Country results for the comparison of calibrated cutpoints and the ordinal alternative. Only aggregated quantities are read."""
from pathlib import Path
import gzip,json,sys
import pandas as pd
import numpy as np

WD=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(WD.parent/"scripts"))
from design import ROOT,COLS,ITEMS
ESS=ROOT/"output/ess"
RESULTS=WD/"results"
CHECK=WD/"checks"
ENDPOINTS={"G18":"high","G19":"low","F41":"high"}
METRICS=["mean","low","middle","high"]


def read():
    with gzip.open(CHECK/"solution.jsonl.gz","rt") as f:
        data=[json.loads(v) for v in f]
    for d in data:
        if d["method"]=="archive":
            assert d["fits"]==5 and d["max_cdf_error"]<1.e-7
        elif d["method"]=="calibrated":
            assert max(t["max_cdf_error"] for t in d["cuts"].values())<1.e-7
            assert d.get("max_original_error",0)<1.e-9
        elif d["method"]=="ordinal":
            z=d["model_checks"]
            assert z["thresholds"]==89 and z["ordered"]==16 and z["continuous"]==4
            assert z["max_logprob_diff"]<1.e-6 and z["max_ordinal_grad_diff"]<1.e-7
            assert all(v["checks"]==10 and v["calls"]==24200 for v in z["kernels"].values())
        else:
            raise ValueError(d["method"])
    return data


def pair_stats(m):
    lo=m["joint_lower"]/m["lower"]
    hi=m["joint_upper"]/m["upper"]
    v1=m["xx"]-m["x"]**2
    v2=m["yy"]-m["y"]**2
    return {"low_group":lo*100,"high_group":hi*100,"gap":(lo-hi)*100,
            "rho":(m["xy"]-m["x"]*m["y"])/np.sqrt(v1*v2)}


def make_country(obj,method,rep,q):
    row=dict(country=obj["country"],method=method,rep=rep,n=obj["n"],k1=obj["k1"])
    for it,a in q["items"].items():
        row[it+"_r"]=a["r"]
        assert a["n_missing"]>0
        for k in METRICS:
            ix=it+"_"+k+"_"
            mult=1 if k=="mean" else 100
            for part in ("observed","missing","all"):
                row[ix+part]=a[part][k]*mult
            row[ix+"S"]=row[ix+"missing"]-row[ix+"observed"]
            row[ix+"D"]=row[ix+"all"]-row[ix+"observed"]
            assert abs(row[ix+"D"]-a["r"]*row[ix+"S"])<1.e-9
    for part in ("cc","all"):
        for name,v in pair_stats(q["pairs"][part]).items(): row[name+"_"+part]=v
    return row


def real_data(data):
    # Main and calibrated results are computed on the same 5 sets of 20 archived copies.
    orig=[o for o in data if o["method"]=="archive"]
    if not orig: return None,None
    rows=[]
    for d in orig:
        for variant in ("raw","calibrated"):
            # The server returns the mean of the fit-level nonlinear pair estimands below.
            row=make_country(d,variant,-1,d[variant])
            if "pair_fit_mean" in d:
                for part in ("cc","all"):
                    for name,v in d["pair_fit_mean"][variant][part].items():row[name+"_"+part]=v
            rows.append(row)
    for obj in data:
        if obj["method"]=="ordinal" and obj["fold"]==0:
            rows.append(make_country(obj,"ordinal",obj["rep"],obj["scored"]))
    r=pd.DataFrame(rows)
    q=r.groupby(["country","method"],as_index=False).mean(numeric_only=True).drop(columns="rep")
    q["fits"]=[5 if s!="ordinal" else len(r[(r.country==c)&(r.method==s)]) for c,s in zip(q.country,q.method)]
    se=pd.DataFrame([{k:t[k] for k in ("country","se_S_mean","se_D_mean","se_S_high","se_D_high",
              "S_mean_min","S_mean_max","max_cdf_error")} for t in orig]).set_index("country")
    origlong=pd.read_csv(ESS/"script_outputs/nonresponse_decomp_results/nonresponse_decomposition_long.csv")
    ccgap=pd.read_csv(ESS/"figures/self_interest_gap_forest_cc_vs_mnar_low02_high_07.csv").set_index("country")
    cccor=pd.read_csv(ESS/"figures/correlation_family_income_and_topinfr.csv").set_index("country")
    raw=q[q.method=="raw"].set_index("country")
    for it in ("G18","G19"):
        ref=origlong.loc[origlong.variable==ITEMS[it]].set_index("country").loc[raw.index]
        for f,z in [("S","selection_contrast"),("D","cc_distortion"),("missing","mu_mis"),("all","mu_pop"),("observed","mu_obs")]:
            np.testing.assert_allclose(raw[it+"_"+ENDPOINTS[it]+"_"+f],100*ref[z],rtol=0,atol=1e-7)
        if it=="G18":
            for s,col in [("S","selection_contrast"),("D","cc_distortion")]:
                np.testing.assert_allclose(se.loc[raw.index,"se_"+s+"_high"],100*ref["se_"+col],rtol=0,atol=1e-7)
    for field,df,mult in (("gap",ccgap,100),("rho",cccor,1)):
        np.testing.assert_allclose(raw[field+"_cc"],mult*df.loc[raw.index,"cc_estimate"],rtol=0,atol=1.e-7)
        if all("pair_fit_mean" in t for t in orig):
            np.testing.assert_allclose(raw[field+"_all"],mult*df.loc[raw.index,"mi_estimate"],rtol=0,atol=1.e-7)
    mean=raw[["G18_r","G18_mean_observed","G18_mean_missing","G18_mean_all","G18_mean_S","G18_mean_D"]].join(se)
    for k in ["S","D"]:
        mean[k+"_lower"]=mean["G18_mean_"+k]-1.96*mean["se_"+k+"_mean"]
        mean[k+"_upper"]=mean["G18_mean_"+k]+1.96*mean["se_"+k+"_mean"]
    return q,mean.reset_index()


def summarize_real(q,mean):
    out=[]
    for method,g in q.groupby("method"):
        if len(g)!=29:continue
        rows=q.loc[q.method=="raw"].set_index("country")
        dif=g.set_index("country").G18_high_all-rows.G18_high_all
        for tag,sub in [("all29",g),("without_DK_IS",g[~g.country.isin(["DK","IS"])])]:
            f=dif.loc[sub.country]
            out.append(dict(method=method,group=tag,countries=len(sub),nfits=int(sub.fits.min()),
                  S18=sub.G18_high_S.mean(),S18_positive=int((sub.G18_high_S>0).sum()),
                  S18_median=sub.G18_high_S.median(),D18=sub.G18_high_D.mean(),
                  D18_abs=sub.G18_high_D.abs().mean(),D18_largest=sub.G18_high_D.abs().max(),
                  G18_mean_S=sub.G18_mean_S.mean(),G18_mean_positive=int((sub.G18_mean_S>0).sum()),
                  G18_mean_D=sub.G18_mean_D.mean(),S19=sub.G19_low_S.mean(),D19=sub.G19_low_D.mean(),
                  G18_mean_abs_from_R2=f.abs().mean(),G18_max_abs_from_R2=f.abs().max(),
                  G18_r_country=rows.loc[sub.country].G18_high_all.corr(sub.set_index('country').G18_high_all),
                  gap_cc=sub.gap_cc.mean(),gap_mi=sub.gap_all.mean(),positive_gaps=int((sub.gap_all>0).sum()),
                  gap_mi_median=sub.gap_all.median(),corr_cc=sub.rho_cc.mean(),corr_mi=sub.rho_all.mean(),
                  neg_correlations=int((sub.rho_all<0).sum())))
    return pd.DataFrame(out)


if __name__=="__main__":
    data=read()
    q,mu=real_data(data)
    if q is not None:
        print("Countries by method",q.groupby("method").size().to_dict())
        if len(mu)==29:
            print(summarize_real(q,mu).round(4).to_string(index=False))
            print("Pointwise score contrast intervals above and below zero",int((mu.S_lower>0).sum()),int((mu.S_upper<0).sum()))
            print("Min/median/max S and D",mu[["G18_mean_S","G18_mean_D"]].agg(["min","median","max"]).round(4))
            print("mean direction stable across five fits",int((mu.S_mean_min>0).sum()),int((mu.S_mean_max<0).sum()))
