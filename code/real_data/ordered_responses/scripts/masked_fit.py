"""Masked training and MI using the unmodified classes of the ESS R2 model."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from design import CODE, COLS, ITEMS, SEED, check_files, fingerprint, load, setup

sys.path.insert(0,str(CODE))
from depend_funcs_ig_poly import (NonIgnorableImputerInfer_poly_reg as Fit,
    NonIgnorableImputerInfer_poly_reg_stand_alone as Infer)

import batch_kernels

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
PARAMS=("log_sigma","W_alpha","W_beta","B","W_gamma","W_zeta","W_kappa",
        "W_coeff_eta","W_coeff_xi")
LAYOUT={"continuous_cols":range(10), "binary_cols":range(10,10), "ordinal_cols":range(10,20)}
START=time.monotonic()


def mark(label):
    print(f"{time.monotonic()-START:.1f}s {label}",flush=True)


def initial(n, p, k1, k2):
    # Preserve the RNG consumption and initialization of real_analysis_admissible.py.
    x=torch.randn(n,1)
    x[:,0]=1
    b=torch.zeros(10,4)
    b[:,0]=torch.logit(torch.tensor(1./5)) + torch.randn(10)*.1
    for k in range(1,4):
        b[:,k]=torch.logit(torch.tensor((k+1)/5))
    b[:,1:]=b.diff(dim=1).log()
    assert b.isfinite().all()
    params={"log_sigma":torch.zeros(10), "W_alpha":torch.zeros(20,1),
            "W_beta":torch.randn(20,k1).tril(), "B":b.clone(),
            "W_gamma":torch.zeros(20,1)-2., "W_zeta":torch.randn(20,k2).tril(),
            "W_kappa":torch.zeros(k2,k1), "W_coeff_eta":torch.zeros(k1,p),
            "W_coeff_xi":torch.zeros(k2,p), **LAYOUT}
    return x,params


def make_model(cls,train,x,cov,params,z):
    obj=cls(train.clone(),x.clone(),cov.clone(),params)
    assert torch.equal(obj.missing_indices,train.isnan())
    # Only the response-process indicator differs between the two analyses.
    # Both impute every missing value, including all artificially masked answers.
    obj.z_variables=z.clone()
    assert torch.all(obj.z_variables.bool() <= obj.missing_indices)
    return obj


@torch.no_grad()
def copies(model,steps=15000,m=20):
    # infer()'s precise draw order. Score/Hessian calculations affect neither
    # the Markov chain nor the random generator. No variance estimates needed.
    for i in range(steps):
        model.sample_eta()
        model.sample_xi()
        model.impute()
        if (i+1)%5000==0:
            mark(f"chain {i+1}")
    out=[]
    for i in range(m):
        model.impute()
        out.append(model.responses.clone())
        for _ in range(10):
            model.sample_eta()
            model.sample_xi()
    return torch.stack(out)


def fit_predict(data,covariates,miss_ind,k1,k2,seed,quick=False,params_out=None):
    """No held-out answers or weights are available here."""
    train=torch.tensor(data, dtype=torch.float64)
    cov=torch.tensor(covariates, dtype=torch.float64)
    z=torch.tensor(miss_ind,dtype=torch.float64)
    torch.manual_seed(seed)
    x,params=initial(len(data),cov.shape[1],k1,k2)
    fit=make_model(Fit,train,x,cov,params,z)
    for name,total in (("Adam",6000),("MySA_Ruppert",3000)):
        with open(os.devnull,"w") as quiet, contextlib.redirect_stdout(quiet):
            fit.fit(optimizer_choice=name,max_iter=12 if quick else total,
                    lr=.01,fix_kappa=False)
        assert np.isfinite(fit.losses).all()
        mark(f"{name} finished")
    params={key:getattr(fit,key).detach().clone() for key in PARAMS}
    assert all(t.isfinite().all() for t in params.values())
    if params_out is not None:
        params_out.update({k:t.numpy().copy() for k,t in params.items()})
    params.update(LAYOUT)
    state=torch.get_rng_state()
    model=make_model(Infer,train,x,cov,params,z)
    nsteps=6 if quick else 15000
    pred=copies(model,steps=nsteps)
    assert pred.shape==(20,*data.shape) and pred.isfinite().all()
    assert (pred[:,train.isfinite()]==train[train.isfinite()]).all()
    if quick:
        torch.set_rng_state(state)
        reference=make_model(Infer,train,x,cov,params,z)
        out=reference.infer(mis_copies=20,M=nsteps,thinning=1,thinning2=10)
        assert torch.equal(pred,torch.stack(out[0]))
        mark("smoke test passed: all 20 copies exactly equal to original infer()")
    return pred.numpy()


def item_summary(values,w,item,truth=False):
    # values are (copies, held-out observations), in storage units.
    income=item=="F41"
    lo=(values<=.25) if income else (values<.35)
    hi=(values>=.65) if income else (values>.45)
    v=values*10
    out=(v<-.5)|(v>(9.5 if income else 8.5))
    metrics={"mean":v, "low":lo, "middle":~(lo|hi), "high":hi, "outside":out}
    result={}
    for key,a in metrics.items():
        by_draw=np.average(a,axis=1,weights=w)
        result[key]=float(by_draw.mean())
        result[key+"_uw"]=float(a.mean())
        if not truth:
            result[key+"_draw_sd"]=float(by_draw.std(ddof=1))
    return result


def matched_moments(v,w):
    # v = (copies, held-out pairs, two scores in G18,F41 order).
    y=10*v[:,:,0]
    x=10*v[:,:,1]
    high=v[:,:,0]>.45
    lower=v[:,:,1]<=.25
    upper=v[:,:,1]>=.65
    def avg(a):
        return float(np.average(a,axis=1,weights=w).mean())
    return {k:avg(a) for k,a in dict(x=x,y=y,xx=x*x,yy=y*y,xy=x*y,
            lower=lower,upper=upper,joint_lower=high&lower,joint_upper=high&upper).items()}


def score(raw,pred,weights,mask):
    items={}
    for item,j in COLS.items():
        use=mask[:,j]
        w=weights[use]
        items[item]=dict(n=int(use.sum()),sw=float(w.sum()),sw2=float(w@w),
            obs=item_summary(raw[None,use,j],w,item,truth=True),
            imp=item_summary(pred[:,use,j],w,item))
    # Secondary check: conditional on a complete original pair, hold out each
    # designated anchor once across folds. The other item may also be masked.
    pairs={}
    jj=[COLS["G18"],COLS["F41"]]
    for anchor in ("G18","F41"):
        use=mask[:,COLS[anchor]] & np.isfinite(raw[:,jj]).all(axis=1)
        w=weights[use]
        pairs[anchor]=dict(n=int(use.sum()),sw=float(w.sum()),
                 n_both=int((use&mask[:,jj].all(axis=1)).sum()),
                 obs=matched_moments(raw[None,use,:][:,:,jj],w),
                 imp=matched_moments(pred[:,use,:][:,:,jj],w))
    return items,pairs


def run(idx,fold,rep,mode,output,quick=False):
    assert 0<=idx<29 and 0<=fold<10 and 0<=rep<5 and mode in ("respondent","standard")
    check_files()
    d,w=load()
    c,k1,k2,y,x,wt,F=setup(d,w,idx)
    dest=Path(output)/f"{mode}_{c}_f{fold+1:02d}_r{rep}.json"
    assert quick or not dest.exists(), dest
    mask=(F==fold)
    train=y.copy()
    train[mask]=np.nan
    assert np.isnan(train).sum()==np.isnan(y).sum()+mask.sum()
    assert np.array_equal(train[~mask],y[~mask],equal_nan=True)
    z=np.isnan(y) if mode=="respondent" else np.isnan(train)
    assert int((z!=np.isnan(train)).sum())==(mask.sum() if mode=="respondent" else 0)
    seed=idx+rep+1000*fold
    mark(f"{c} {mode} fold={fold+1} rep={rep} seed={seed} K={k1},{k2} n={len(y)} masked={mask.sum()}")
    # Optional post-fit diagnostic on as-yet unseen folds, without changing RNG.
    captured={} if not quick and fold>=2 and mode=="respondent" else None
    predictions=fit_predict(train,x,z,k1,k2,seed,quick=quick,params_out=captured)
    items,pairs=score(y,predictions,wt,mask)
    res=dict(country=c,idx=idx,fold=fold+1,rep=rep,mode=mode,mask_seed=SEED,fit_seed=seed,
             mask_sha256=fingerprint(mask),k1=k1,k2=k2,n=len(y),copies=len(predictions),
             adam=12 if quick else 6000,sa=12 if quick else 3000,chain=6 if quick else 15000,
             seconds=round(time.monotonic()-START,3),kernels=batch_kernels.info,items=items,pairs=pairs)
    if not quick:
        if batch_kernels.info["eta"]["calls"]:
            for v in batch_kernels.info.values():
                assert v["calls"]==24200 and v["checks"]==len(batch_kernels.N_CHECK)
        tmp=dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(res,allow_nan=False,sort_keys=True)+"\n")
        tmp.replace(dest)
        if captured is not None:
            from cut_stats import store_cut
            store_cut(c,fold+1,rep,y,predictions,wt,mask,x,F,train,captured,mode)
    mark("finished")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",type=int)
    p.add_argument("--quick",action="store_true")
    p.add_argument("--batch",action="store_true")
    p.add_argument("--output",default="out")
    a=p.parse_args()
    if a.batch:
        batch_kernels.install()
    # First 58 tasks give the first mask and seed for both variants.
    # Next 232 repeat that mask with the other four seeds.
    # Then each of nine complementary folds gets one fit for each variant.
    block,r=divmod(a.task,58)
    mode=("respondent","standard")[r//29]
    fold,rep=(0,block) if block<5 else (block-4,0)
    run(r%29,fold,rep,mode,a.output,quick=a.quick)
