"""Score the archived country fits and replay the first two folds with identical seeds."""
from pathlib import Path
import argparse,json,sys
import numpy as np
from design import load,setup,check_files,fingerprint,CODE,ROOT
from cut_stats import score_application,store_cut
import masked_fit as mf
from archive_totals import Reader,aggregate


def run(i,full,quick=False):
    check_files()
    group,idx=divmod(i,29)
    c,k1,k2,y,x,w,F=setup(*load(),idx)
    if full:
        assert 0<=i<29
        fits=[]
        for rep in range(5):
            src=CODE/"real_data/admissible_aic/res"/f"{c}_K{k1}_{k2}_rep{rep}.pkl"
            with src.open("rb") as f:
                q=Reader(f).load()
            assert len(q)==11 and len(q[0])==20
            assert np.array_equal(q[10].numpy(),y,equal_nan=True)
            pred=np.stack([t.numpy() for t in q[0]])
            assert np.isfinite(pred).all() and (pred[:,np.isfinite(y)]==y[np.isfinite(y)]).all()
            fits.append(score_application(y,pred,w))
            del q,pred
        obj=aggregate(fits)
        obj.update(country=c,fits=5,copies=20,
          S5_fit_min=min(v["items"]["G18_high_5"]["S"] for v in fits),
          S5_fit_max=max(v["items"]["G18_high_5"]["S"] for v in fits))
        file=Path("cut_out")/f"application_{c}.json"
        temp=file.with_suffix(".tmp")
        temp.write_text(json.dumps(obj,allow_nan=False,sort_keys=True)+"\n")
        temp.replace(file)
    else:
        assert 0<=group<10
        mask=(F==group)
        train=y.copy()
        train[mask]=np.nan
        z=np.isnan(y)
        p={}
        mf.batch_kernels.install()
        predicted=mf.fit_predict(train,x,z,k1,k2,idx+1000*group,quick=quick,params_out=p)
        if not quick:
            ref=json.loads((Path("out")/f"respondent_{c}_f{group+1:02d}_r0.json").read_text())
            v,b=mf.score(y,predicted,w,mask)
            assert ref["mask_sha256"]==fingerprint(mask)
            err=max(abs(v[j]["imp"][k]-ref["items"][j]["imp"][k]) for j in v for k in v[j]["imp"])
            assert err<1e-10
            print("Maximum difference in matched original scores",err)
            store_cut(c,group+1,0,y,predicted,w,mask,x,F,train,p,"respondent")
    print("Finished",c,group,full)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("i",type=int)
    p.add_argument("--archive",action="store_true")
    p.add_argument("--quick",action="store_true")
    a=p.parse_args()
    run(a.i,a.archive,a.quick)
