"""Fixed-cutoff sensitivity. This module only scores completed imputations."""
import json
from pathlib import Path
import sys

import numpy as np
from design import COLS, fingerprint

HERE=Path(__file__).resolve().parent
SOL=HERE/"calibration" if (HERE/"calibration"/"calibrate.py").exists() else HERE.parent/"calibration/scripts"
sys.path.insert(0,str(SOL))
from calibrate import fit_cutoffs,apply_cutoffs

NAMES=("G18_high_4p5","G18_high_5","G18_fair_R2","G18_fair_upper5","G18_fair_3_5",
       "G19_low_3p5","G19_low_3","G19_low_4p5","G19_low_5")


def events(y,item):
    # Draws on the work scale. Keep integer observations classified as before.
    if item=="G18":
        return dict(G18_high_4p5=y>.45,G18_high_5=y>=.50,
                    G18_fair_R2=(y>=.35)&(y<=.45),G18_fair_upper5=(y>=.35)&(y<.5),
                    G18_fair_3_5=(y>.30)&(y<.50))
    if item=="G19":
        # The two larger cuts illustrate the literal proposal. They do not
        # preserve the observed event 'unfairly low' on the G19 scale.
        return dict(G19_low_3p5=y<.35,G19_low_3=y<=.30,G19_low_4p5=y<.45,G19_low_5=y<.50)
    raise ValueError(item)


def truth(y,name):
    if name.startswith("G18_high"):return y>=.5
    if name.startswith("G18_fair"):return y==.4
    return y<=.3


def share(a,w):
    return float(np.average(a,axis=1,weights=w).mean()*100)


def group_gap(top,x,w):
    low=x<=.25
    high=x>=.65
    assert share(low,w)>0 and share(high,w)>0
    return 100*(share(low&top,w)/share(low,w)-share(high&top,w)/share(high,w))


def testcut(c,fold,rep,y,pred,w,mask,mode,cut=None,adjusted=None):
    out=dict(country=c,fold=fold,rep=rep,mode=mode,mask_sha256=fingerprint(mask),items={},pairs={})
    for item in ("G18","G19"):
        j=COLS[item]
        use=mask[:,j]
        assert np.isfinite(y[use,j]).all()
        wt=w[use]
        for name,ev in events(pred[:,use,j],item).items():
            actual=truth(y[use,j],name)
            out["items"][name]=dict(n=int(use.sum()),sw=float(wt.sum()),
                  obs=share(actual[None,:],wt),imp=share(ev,wt),
                  obs_uw=100*float(actual.mean()),imp_uw=100*float(ev.mean()))
        if adjusted is not None:
            adj=adjusted[:,use,j]
            for name in (["G18_high_cal","G18_fair_cal"] if item=="G18" else ["G19_low_cal"]):
                actual=truth(y[use,j],name)
                ev=truth(adj,name)
                out["items"][name]=dict(n=int(use.sum()),sw=float(wt.sum()),
                 obs=share(actual[None,:],wt),imp=share(ev,wt),
                 obs_uw=100*float(actual.mean()),imp_uw=100*float(ev.mean()))
    for anchor in ["G18","F41"]:
        use=mask[:,COLS[anchor]]&np.isfinite(y[:,0])&np.isfinite(y[:,7])
        w1=w[use]
        def sums(ev,x):
            return [share(z,w1) for z in (x<=.25,x>=.65,(x<=.25)&ev,(x>=.65)&ev)]
        a=pred[:,use,7]; b=pred[:,use,0]
        d={"n":int(use.sum()),"sw":float(w1.sum()),
           "truth":sums(y[None,use,7]>=.5,y[None,use,0]),
           "R2":sums(a>.45,b),"fixed5":sums(a>=.5,b)}
        if adjusted is not None:
            d["calibrated"]=sums(adjusted[:,use,7]>=.5,adjusted[:,use,0])
        out["pairs"][anchor]=d
    if cut:
        out["max_cdf_error"]=float(max(z["max_cdf_error"] for z in cut.values()))
    return out


def store_cut(c,fold,rep,y,pred,w,mask,x,F,train,params,mode):
    cut,adjusted=None,None
    if mode=="respondent":
        cols={k:COLS[k] for k in ("G18","G19","F41")}
        cut=fit_cutoffs(train,x,w,F>=0,params,cols)
        adjusted=apply_cutoffs(pred,np.isnan(train),cut,cols)
    out=testcut(c,fold,rep,y,pred,w,mask,mode,cut,adjusted)
    name=Path("cut_out")/f"test_{mode}_{c}_f{fold:02d}_r{rep}.json"
    part=name.with_suffix(".tmp")
    part.write_text(json.dumps(out,sort_keys=True,allow_nan=False)+"\n")
    part.replace(name)


def score_application(raw,full,w):
    ans={}
    for item in ("G18","G19"):
        j=COLS[item]
        z=np.isfinite(raw[:,j])
        for name,ev in events(full[:,:,j],item).items():
            obs=share(truth(raw[z,j],name)[None,:],w[z])
            imp=share(ev[:,~z],w[~z])
            r=w[~z].sum()/w.sum()
            ans[name]=dict(obs=obs,missing=imp,all=obs+r*(imp-obs),S=imp-obs,D=r*(imp-obs))
    x=full[:,:,0]
    top=full[:,:,7]
    return dict(items=ans,gap_R2=group_gap(top>.45,x,w),gap_5=group_gap(top>=.5,x,w))
