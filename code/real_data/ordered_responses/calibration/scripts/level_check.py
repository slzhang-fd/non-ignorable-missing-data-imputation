"""Replay only fold 1, rep 0 for the option-level check.
Source fits saved only grouped shares. Check every grouped value against the
completed run, then export only country summaries. No individual scores saved.
"""
from pathlib import Path
import sys,json,hashlib,csv,gzip,math
from collections import Counter
import numpy as np
from run_solution import old_fit,check_files,setup,load,fingerprint,COLS,mf
from calibrate import fit_cutoffs,apply_cutoffs

DIR=Path("levels")


def distribution(values,w,k):
    # Rows are imputations, columns are eligible held-out respondents.
    x=values.astype(np.int64)
    assert np.array_equal(x,values) and (x>=0).all() and (x<k).all()
    f=np.array([np.average(x==a,axis=1,weights=w).mean() for a in range(k)])
    np.testing.assert_allclose(f.sum(),1.,atol=1.e-12,rtol=0)
    return f


def replay(task,quick=False):
    assert 0<=task<58
    block,idx=divmod(task,29)
    tag="ordinal" if block else "calibrated"
    check_files()
    c,k1,k2,y,x,w,F=setup(*load(),idx)
    mask=F==0
    train=y.copy()
    train[mask]=np.nan
    z=np.isnan(y)
    assert not (mask&z).any()
    ref=json.loads((Path("out")/f"{tag}_{c}_f01_r0.json").read_text())
    assert (ref["seed"],ref["mask_sha256"],ref["copies"])==(idx,fingerprint(mask),20)
    file=DIR/f"{tag}_{c}.json"
    assert quick or not file.exists()
    if block:
        from ordered import ordinal_fit
        imps,_=ordinal_fit(train,x,z,k1,k2,idx,quick)
        methods=[("ordinal",imps,ref["scored"])]
    else:
        imps,param=old_fit(train,x,z,k1,k2,idx,quick)
        cal=fit_cutoffs(train,x,w,F>=0,param,COLS)
        rec=apply_cutoffs(imps,np.isnan(train),cal,COLS)
        methods=[("nearest",imps,ref["unchanged"]),("calibrated",rec,ref["scored"])]
    result={}
    audit=[]
    for name,pred,base in methods:
        assert pred.shape==(20,*y.shape) and np.isfinite(pred).all()
        assert (pred[:,np.isfinite(train)]==train[np.isfinite(train)]).all()
        scores,_=mf.score(y,pred,w,mask)
        if not quick:
            audit.extend([abs(scores[it]["imp"][k]-base["items"][it]["imp"][k])
                    for it in COLS for k in scores[it]["imp"]])
            assert max(audit)<1e-9,(name,c,max(audit))
        result[name]={}
        for it,j in COLS.items():
            k=10 if it=="F41" else 9
            use=mask[:,j]
            wf=w[use]
            truth=np.rint(10*y[None,use,j])
            obs=distribution(truth,wf,k)
            retained=(F[:,j]>=1)
            empirical=distribution(np.rint(10*train[None,retained,j]),w[retained],k)
            v=10*pred[:,use,j]
            # Nearest integer with capped endpoints is a diagnostic extension
            # of the paper's grouped half-step rules to all options.
            if name=="nearest":
                values=np.clip(np.floor(v+0.5),0,k-1)
            else:
                values=np.rint(v)
                np.testing.assert_allclose(v,values,rtol=0,atol=1e-12)
            shares=distribution(values,wf,k)
            sel=3 if it in ("F41",) else 4
            upper=7 if it=="F41" else 5
            for vec,spec in [(obs,scores[it]["obs"]),(shares,scores[it]["imp"])]:
                np.testing.assert_allclose([vec[:sel].sum(),vec[sel:upper].sum(),vec[upper:].sum()],
                              [spec[a] for a in ["low","middle","high"]],rtol=0,atol=1.e-10)
            # These are predictive scores of the delivered empirical distributions.
            # All fitted methods use 20 draws, with the same held-out weights.
            grid=np.arange(k-1)[None,:]
            target=(truth.reshape(-1,1)<=grid)
            cum=(values[:,:,None]<=grid).mean(0)
            train_cum=empirical.cumsum()[:-1][None,:]
            rps=float(np.average(((cum-target)**2).mean(1),weights=wf))
            train_rps=float(np.average(((train_cum-target)**2).mean(1),weights=wf))
            result[name][it]=dict(n=int(use.sum()),obs=obs.tolist(),imp=shares.tolist(),
                  train=empirical.tolist(),rps=rps,train_rps=train_rps)
    if not quick:
        assert audit
        payload=dict(country=c,method=tag,hash=ref["mask_sha256"],maxdiff=max(audit),items=result)
        tmp=file.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload,allow_nan=False,sort_keys=True)+"\n")
        tmp.replace(file)
    print("Matched category audit",tag,c,round(max(audit or [0]),14),flush=True)


def pack():
    # Keep small individual-level category totals on the server. Return averages
    # across countries plus country-level distances and aggregate grouped rates.
    data=[]
    seen=set()
    for path in sorted(DIR.glob("*_??.json")):
        assert path.is_file() and not path.is_symlink() and path.stat().st_size<35000
        d=json.loads(path.read_text())
        c=d["country"]
        assert c.isalpha() and len(c)==2 and c.isupper()
        assert d["maxdiff"]<1e-9 and len(d["hash"])==64
        for method,items in d["items"].items():
            assert method in ("nearest","ordinal","calibrated")
            assert set(items)==set(COLS)
            assert (c,method) not in seen
            seen.add((c,method))
            for it,v in items.items():
                k=10 if it=="F41" else 9
                a,b,tr=(np.asarray(v[t]) for t in ("obs","imp","train"))
                assert all(x.shape==(k,) and x.min()>=0 and abs(x.sum()-1)<1.e-10 for x in (a,b,tr))
                row=dict(country=c,method=method,item=it,mask_sha256=d["hash"],maxdiff=d["maxdiff"],
                         n=v["n"],tv=float(50*np.abs(a-b).sum()),max_pp=float(100*np.max(abs(a-b))),
                         rps=v["rps"],tv_train=float(50*np.abs(a-tr).sum()),train_rps=v["train_rps"])
                lo,hi=(3,7) if it=="F41" else (4,5)
                for label,x in (("obs",a),("imp",b)):
                    for field,sl in (("low",x[:lo]),("middle",x[lo:hi]),("high",x[hi:])):
                        row[label+"_"+field]=float(100*sl.sum())
                data.append((row,a,b,tr))
    assert len(seen)==29*3 and len(data)==29*3*6
    full=[]
    for method in ("nearest","calibrated","ordinal"):
        for it in COLS:
            group=[v for v in data if v[0]["method"]==method and v[0]["item"]==it]
            assert len(set(x[0]["country"] for x in group))==len(group)==29
            avs=[100*np.mean([v[i] for v in group],axis=0) for i in (1,2,3)]
            for j,(a,b,t) in enumerate(zip(*avs)):
                full.append(dict(item=it,method=method,option=j,obs=float(a),imp=float(b),train=float(t)))
    out=Path("options.json.gz")
    out.write_bytes(gzip.compress(json.dumps(dict(countries=[v[0] for v in data],levels=full),
            sort_keys=True,allow_nan=False,separators=(",",":")).encode(),mtime=0))
    print("Verified grouped scores across all 58 replays.")
    print(hashlib.sha256(out.read_bytes()).hexdigest(),out)


if __name__=="__main__":
    if sys.argv[1]=="pack":
        pack()
    else:
        replay(int(sys.argv[1]),"--quick" in sys.argv[2:])
