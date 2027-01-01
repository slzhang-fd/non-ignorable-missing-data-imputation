"""Independent sensitivity runs. Read the R2 package, write only aggregate outputs."""
from pathlib import Path
import argparse,json,os,sys,time
import numpy as np
import torch
BASE=Path(__file__).resolve().parent
parent=BASE.parent if (BASE.parent/"design.py").exists() else BASE.parents[1]/"scripts"
sys.path.insert(0,str(parent))
from design import check_files,setup,load,fingerprint,COLS
import masked_fit as mf
from calibrate import fit_cutoffs,apply_cutoffs,export_boundaries


def old_fit(train,cov,z,k1,k2,seed,quick):
    capture={}
    original=mf.make_model
    def capture_params(cls,trn,x,xcov,params,ind):
        if cls is mf.Infer:
            for key in mf.PARAMS:
                capture[key]=params[key].detach().numpy().copy()
        return original(cls,trn,x,xcov,params,ind)
    mf.make_model=capture_params
    mf.batch_kernels.install()
    try:
        predictions=mf.fit_predict(train,cov,z,k1,k2,seed,quick=quick)
    finally:
        mf.make_model=original
    return predictions,capture


def full_score(y,pred,w,valid):
    # For the three items entering substantive analyses, score original
    # missing cells and the full sample separately.
    result={}
    for item in ("G18","G19","F41"):
        j=COLS[item]
        R=np.isfinite(y[:,j])
        assert np.array_equal(valid[:,j],R)
        result[item]={"r":float(w[~R].sum()/w.sum()),"n_missing":int((~R).sum())}
        for name,values,weights in (("observed",y[None,R,j],w[R]),
                                    ("missing",pred[:,~R,j],w[~R]),
                                    ("all",pred[:,:,j],w)):
            val=mf.item_summary(values,weights,item,truth=True)
            result[item][name]={key:val[key] for key in ("low","middle","high","mean")}
        for k in ("low","middle","high","mean"):
            a=result[item]
            assert abs(a["all"][k]-((1-a["r"])*a["observed"][k]+a["r"]*a["missing"][k]))<1.e-10
    jj=[COLS["G18"],COLS["F41"]]
    complete=np.isfinite(y[:,jj]).all(axis=1)
    pairs={"cc":mf.matched_moments(y[None,complete,:][:,:,jj],w[complete]),
           "all":mf.matched_moments(pred[:,:,jj],w)}
    return {"items":result,"pairs":pairs}


def run(a):
    started=time.monotonic()
    check_files()
    r,cidx=divmod(a.task,29)
    assert 0<=r<5 and 0<=a.fold<=10 and (a.fold<=1 or r==0)
    frame,ww=load()
    c,k1,k2,y,x,w,F=setup(frame,ww,cidx)
    key=f"{a.method}_{c}_f{a.fold:02d}_r{r}"
    dest=Path("out")/(key+".json")
    assert a.quick or not dest.exists(),dest
    mask=(F==a.fold-1) if a.fold else np.zeros_like(y,dtype=bool)
    train=y.copy()
    train[mask]=np.nan
    z=np.isnan(y)
    seed=cidx+r+max(0,a.fold-1)*1000
    print(key,"K",k1,k2,"seed",seed,"hidden",mask.sum(),flush=True)
    assert np.array_equal(np.isnan(train),z|mask) and not (mask&z).any()
    result=dict(country=c,idx=cidx,method=a.method,fold=a.fold,rep=r,seed=seed,n=len(y),
                mask_sha256=fingerprint(mask),k1=k1,k2=k2)
    if a.method=="calibrated":
        predictions,params=old_fit(train,x,z,k1,k2,seed,a.quick)
        cut=fit_cutoffs(train,x,w,F>=0,params,COLS)
        adjusted=apply_cutoffs(predictions,np.isnan(train),cut,COLS)
        result["cuts"]=export_boundaries(cut)
        result["kernels"]=mf.batch_kernels.info
        if a.fold:
            raw_items,raw_pairs=mf.score(y,predictions,w,mask)
            if not a.quick:
                src=BASE.parent/"out"/f"respondent_{c}_f{a.fold:02d}_r{r}.json"
                raw=json.loads(src.read_text())
                assert raw["mask_sha256"]==result["mask_sha256"] and raw["fit_seed"]==seed
                maxdiff=max(abs(raw_items[it][part][m]-raw["items"][it][part][m])
                            for it in COLS for part in ("obs","imp") for m in raw_items[it][part])
                result["max_original_error"]=maxdiff
                print("max difference from matched base",maxdiff,flush=True)
            result["unchanged"]=dict(items=raw_items,pairs=raw_pairs)
        else:
            result["unchanged"]=full_score(y,predictions,w,F>=0)
        predictions=adjusted
    elif a.method=="ordinal":
        from ordered import ordinal_fit
        predictions,diagnostics=ordinal_fit(train,x,z,k1,k2,seed,a.quick)
        result["model_checks"]=diagnostics
    else:
        raise ValueError(a.method)
    assert np.isfinite(predictions).all()
    assert (predictions[:,np.isfinite(train)]==train[np.isfinite(train)]).all()
    for it,j in COLS.items():
        v=predictions[:,:,j]*10
        assert np.allclose(v,np.round(v)) and v.min()>=0 and v.max()<=(9 if it=="F41" else 8)
    if a.fold:
        items,pairs=mf.score(y,predictions,w,mask)
        result["scored"]=dict(items=items,pairs=pairs)
    else:
        result["scored"]=full_score(y,predictions,w,F>=0)
    result["seconds"]=time.monotonic()-started
    result["copies"]=len(predictions)
    if not a.quick:
        tmp=dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(result,sort_keys=True,allow_nan=False)+"\n")
        tmp.replace(dest)
    print(key,"finished",round(result["seconds"],1),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",type=int)
    p.add_argument("method",choices=["calibrated","ordinal"])
    p.add_argument("--fold",default=1,type=int,help="1 for the locked holdout or 0 for a separate full sample sensitivity fit")
    p.add_argument("--quick",action="store_true")
    run(p.parse_args())
