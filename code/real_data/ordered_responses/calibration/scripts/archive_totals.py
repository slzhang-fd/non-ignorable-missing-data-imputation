"""In-place sensitivity on selected R2 draws. Save only 29 aggregate country summaries.
Requires the original restricted archive on its host. No respondent or parameter exports.
"""
from collections import OrderedDict
from pathlib import Path
import sys,os,io,pickle,json
import numpy as np
import torch
from run_solution import full_score
from design import CODE,ROOT,check_files,load,setup,COLS
from calibrate import fit_cutoffs,apply_cutoffs,export_boundaries
sys.path.insert(0,str(CODE/"real_data/cv_5fold"))
from _unpack import unpack_params

class Reader(pickle.Unpickler):
    def find_class(self,module,name):
        if (module,name)==("torch.storage","_load_from_bytes"):
            return lambda data:torch.load(io.BytesIO(data),map_location="cpu",weights_only=True)
        if (module,name)==("torch._utils","_rebuild_tensor_v2"):
            return torch._utils._rebuild_tensor_v2
        if (module,name)==("collections","OrderedDict"):
            return OrderedDict
        raise ValueError((module,name))


def moment_rw(q,y,w):
    # Supplement D.6, using either the unrounded 0..8 score or the G18 indicator.
    comp,sc,observed,D,lam=q[:5]
    m=len(comp)
    n=len(w)
    w=torch.tensor(w/w.sum())
    r=torch.tensor(np.isfinite(y[:,7])).double()
    v=torch.stack([f[:,7] for f in comp])
    # Columns are the score, then the proportion in % for checking Table 2.
    h=torch.stack([10*v,100*(v>.45).double()],dim=2)
    pr=w@r
    miss=1-pr
    obs=torch.einsum("n,mnk->k",w*r,h)/(pr*m)
    unc=torch.einsum("n,mnk->k",w*(1-r),h)/(miss*m)
    pop=torch.einsum("n,mnk->k",w,h)/m
    a=r[None,:,None]*(h-obs)/pr
    b=(1-r)[None,:,None]*(h-unc)/miss
    c=h-pop
    u=torch.cat([b-a,c-a],dim=2)
    direct=w[:,None]*u.mean(0)
    k=sum(t.T@(s-observed) for t,s in zip(u,sc))/(n*m)
    influence=direct+(D@k.T)/n
    rw=influence.square().sum(0).sqrt()
    cov=direct.T@direct + k@lam@k.T/n
    cross=direct.T@D@k.T/n
    torch.testing.assert_close(rw.square(),(cov+cross+cross.T).diagonal(),atol=1e-8,rtol=1e-8)
    torch.testing.assert_close(pop-obs,miss*(unc-obs))
    assert rw.isfinite().all()
    return np.r_[obs.numpy(),unc.numpy(),pop.numpy(),rw.numpy()]


def aggregate(values):
    if isinstance(values[0],dict):
        return {k:aggregate([row[k] for row in values]) for k in values[0]}
    return float(np.mean(values))


def fitted_pair_averages(fits):
    # Ratios and correlations are computed within each 20-imputation fit
    # before averaging across the five fits, as in the R2 point estimates.
    ans={}
    for part in ("cc","all"):
        values=[]
        for fit in fits:
            m=fit["pairs"][part]
            pl=m["joint_lower"]/m["lower"]
            ph=m["joint_upper"]/m["upper"]
            vx=m["xx"]-m["x"]**2
            vy=m["yy"]-m["y"]**2
            rho=(m["xy"]-m["x"]*m["y"])/np.sqrt(vx*vy)
            values.append(dict(low_group=100*pl,high_group=100*ph,gap=100*(pl-ph),rho=rho))
        ans[part]=aggregate(values)
    return ans


def archive(i):
    check_files()
    frame,weights=load()
    c,k1,k2,y,x,w,folds=setup(frame,weights,i)
    estimates=[]
    calibrated=[]
    rw=[]
    check=[]
    for rep in range(5):
        source=CODE/"real_data/admissible_aic/res"/f"{c}_K{k1}_{k2}_rep{rep}.pkl"
        with source.open("rb") as stream:
            obj=Reader(stream).load()
        assert len(obj)==11 and len(obj[0])==20 and len(obj[1])==20
        torch.testing.assert_close(obj[10],torch.tensor(y),equal_nan=True)
        full=torch.stack(obj[0]).numpy()
        assert np.isfinite(full).all() and (full[:,np.isfinite(y)]==y[np.isfinite(y)]).all()
        params=unpack_params(obj[9],k1,k2)
        params={k:v.numpy() for k,v in params.items() if isinstance(v,torch.Tensor)}
        cut=fit_cutoffs(y,x,w,folds>=0,params,COLS)
        adjusted=apply_cutoffs(full,np.isnan(y),cut,COLS)
        estimates.append(full_score(y,full,w,folds>=0))
        calibrated.append(full_score(y,adjusted,w,folds>=0))
        rw.append(moment_rw(obj,y,w))
        check.extend(v['max_cdf_error'] for v in cut.values())
        del obj,full,adjusted,params
    z=np.stack(rw)
    original=aggregate(estimates)
    out=dict(country=c,k1=k1,k2=k2,n=len(y),fits=5,copies=20,method="archive",
             raw=original,calibrated=aggregate(calibrated),
             pair_fit_mean=dict(raw=fitted_pair_averages(estimates),calibrated=fitted_pair_averages(calibrated)),
             max_cdf_error=max(check),se_S_mean=float(np.median(z[:,6])),
             se_S_high=float(np.median(z[:,7])),se_D_mean=float(np.median(z[:,8])),
             se_D_high=float(np.median(z[:,9])),
             S_mean_min=float((z[:,2]-z[:,0]).min()),S_mean_max=float((z[:,2]-z[:,0]).max()))
    stats=original["items"]["G18"]
    assert np.allclose(z[:,:6].mean(0),[a for k in ("observed","missing","all")
                  for a in (stats[k]["mean"],100*stats[k]["high"])],atol=1.e-10,rtol=1.e-10)
    file=Path("country_summary")/f"archive_{c}.json"
    assert not file.exists()
    part=file.with_suffix(".tmp")
    part.write_text(json.dumps(out,allow_nan=False,sort_keys=True)+"\n")
    part.replace(file)
    print(c,"five original fits checked",flush=True)


if __name__=="__main__":
    i=int(sys.argv[1])
    assert 0<=i<29
    archive(i)
