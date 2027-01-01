# Additional chains for Iceland and Italy at fixed parameter estimates (Supplement D.8, Table S9, Figure S24).
# Two independently seeded chains per country: 2,000 sweeps, then 2,000 completions with 10 sweeps between them.
# No model is fitted. Needs the saved fits in code/real_data/admissible_aic/res (through readfit.py) and the
# package polyagamma.
#     export REPRO=/path/to/reproducibility_materials
#     cd $REPRO && python code/real_data/chain_diagnostics/readfit.py param > output/ess/chain_diagnostics/params.jsonl
#     python code/real_data/chain_diagnostics/chain_check.py IS      # then IT
# Output: output/ess/chain_diagnostics/{IS,IT}_chain{1,2}.csv (one row per completion). Seeds: 90700 + 10 * country + chain.
import os, sys, time, types, importlib, math, io, contextlib
from pathlib import Path
import numpy as np
import torch
import pandas as pd
import polyagamma
from polyagamma import random_polyagamma
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
root=Path(os.environ["REPRO"]).resolve()
dest=root/"output"/"ess"/"chain_diagnostics"
code=root/"code"
aic=code/"real_data"/"admissible_aic"
data=root/"data"/"ess"
sys.path[:0]=[str(code),str(aic)]
class IntPG:
    """Provide pgdrawv for the integer shapes 1 and 2 only."""
    def __init__(self, seed=1):
        self.gen=np.random.default_rng(seed)
    def pgdrawv(self,h,z,out):
        if not z.size: return
        assert (h[0] in (1,2)) and np.all(h==h[0])
        assert np.isfinite(z).all()
        out[:]=random_polyagamma(float(h[0]), z, method="devroye", random_state=self.gen)
        assert np.isfinite(out).all() and (out>0).all()
pgm=types.ModuleType('pypolyagamma')
pgm.PyPolyaGamma=IntPG
sys.modules["pypolyagamma"]=pgm
import depend_funcs_ig_poly as lib
import _per_country_dims as ds
old_eta=lib.sample_eta_nonig_poly_reg_jit
old_xi=lib.sample_xi_combined_reg_jit
checked=set()
def calc(A,mu,z):
    # precision = LL^T, covariance = L^{-T}L^{-1}
    k=z.shape[1]
    if k==1:
        v=1.0/A.reshape(-1,1)
        out=mu*v+torch.sqrt(v)*z
    else:
        # Same covariance Cholesky orientation as original code.
        L,info=torch.linalg.cholesky_ex(A)
        assert not torch.any(info)
        C=torch.cholesky_inverse(L)
        Lc,info=torch.linalg.cholesky_ex(C)
        assert not torch.any(info)
        out=(torch.bmm(C,mu.unsqueeze(-1))+torch.bmm(Lc,z.unsqueeze(-1))).squeeze(-1)
    assert torch.isfinite(out).all()
    return out
def verify(name,orig,args,v):
    if name not in checked:
        ref=orig(*args)
        print(name,'vs original kernel, max abs err', (ref-v).abs().max().item(),flush=True)
        torch.testing.assert_close(ref,v,rtol=1e-9,atol=2e-10)
        checked.add(name)
def eta_batched(*args):
    yc,yb,zo,bc,bb,bo,ac,ab,ao,prec,k,xi,fx,om,oo,z=args
    assert yb.shape[1]==0 and not bb.numel()
    base=bc.T@(prec[:,None]*bc)+torch.eye(k.shape[1])+k.T@k
    A=base+(oo@((bo[:,:,None]*bo[:,None,:]).flatten(1))).reshape(-1,k.shape[1],k.shape[1])
    m=((yc-ac)*prec)@bc + (oo*(zo-ao))@bo + xi@k + fx
    v=calc(A,m,z)
    verify("eta",old_eta,args,v)
    return v
def xi_batched(*args):
    zv,w,g,ek,fx,om,z=args
    assert w.shape[1]==1
    a=1+om@(w*w)
    m=ek+(zv-.5-om*g)@w+fx
    v=calc(a,m,z)
    verify("xi",old_xi,args,v)
    return v
lib.sample_eta_nonig_poly_reg_jit=eta_batched
lib.sample_xi_combined_reg_jit=xi_batched
# Equivalent inverse transform using the nearer normal tail. Rounding a normal
# CDF to 1 and applying icdf(1) can otherwise create a nonfinite latent draw.
import inspect, textwrap
def truncnorm(lower,upper,t,omega):
    a=(lower-t)*omega.sqrt()
    b=(upper-t)*omega.sqrt()
    flip=a>0
    u=torch.rand_like(t)
    lo=.5*torch.erfc(torch.where(flip,b,-a)/math.sqrt(2))
    hi=.5*torch.erfc(torch.where(flip,a,-b)/math.sqrt(2))
    p=lo+torch.where(flip,1.-u,u)*(hi-lo)
    q=torch.special.ndtri(p)
    z=t+torch.where(flip,-q,q)/omega.sqrt()
    assert torch.all((z>=lower)&(z<=upper)) and torch.all(torch.isfinite(z))
    return z
lib.truncnorm=truncnorm
for cls in [lib.NonIgnorableImputerInfer_poly_reg,lib.NonIgnorableImputerInfer_poly_reg_stand_alone]:
    src=textwrap.dedent(inspect.getsource(cls.sample_eta))
    start=src.index('    GD_upper')
    end=src.index('    StandNormals')
    src=src[:start]+'    self.z_ord=truncnorm(D_lower,D_upper,temp_ord,Omega_ord)\n'+src[end:]
    ns={}
    exec(src,lib.__dict__,ns)
    cls.sample_eta=ns['sample_eta']

def load_data(country):
    ci=ds.COUNTRY_NAMES.index(country)
    dd=pd.read_csv(data/"response_xcov_data.csv")
    ww=pd.read_csv(data/"post_weights.csv")
    assert np.array_equal(dd.cntry.values,ww.iloc[:,0].values)
    assert list(dd.columns[[1,8,9,13,17]])==['hinctnta','topinfr','btminfr','sofrwrk','sofrdst']
    rows=dd.cntry==ci
    W=torch.tensor(ww.loc[rows].values[:,1])
    rr=torch.tensor(dd.loc[rows].values[:,1:21])
    X=torch.tensor(dd.loc[rows].values[:,21:-1])
    return ci,rr,X,W/W.sum()
def dims(ci):
    # Selected dimensions for the two diagnostic countries in Table S5.
    return {16:(1,1),17:(5,1)}[ci]
import json
def init(country,chain):
    ci,r,X,W=load_data(country)
    seed=90700+ci*10+chain
    torch.manual_seed(seed)
    k,h=dims(ci)
    row={v['country']:v for v in map(json.loads,(dest/'params.jsonl').read_text().splitlines())}[country]
    rep={'IS':2,'IT':1}[country]
    assert row['file']==f'{country}_K{k}_{h}_rep{rep}.pkl' and len(r)==row['n']
    param=torch.tensor(row['params'])
    mask=torch.ones(20,k,dtype=torch.bool).tril()
    chunks=[10,10,int(mask.sum()),40,20,20,k,k*10,10]
    assert sum(chunks)==row['p']==len(param)
    ls,al,bt,b,g,z,kp,ce,cx=param.split(chunks)
    a=torch.zeros(20,1)
    a[:10,0]=al
    bb=torch.zeros(20,k)
    bb[mask]=bt
    p=dict(log_sigma=ls,W_alpha=a,W_beta=bb,B=b.reshape(10,4),
           W_gamma=g.reshape(20,1),W_zeta=z.reshape(20,1),W_kappa=kp.reshape(1,k),
           W_coeff_eta=ce.reshape(k,10),W_coeff_xi=cx.reshape(1,10),
           continuous_cols=range(10),binary_cols=range(10,10),ordinal_cols=range(10,20))
    m=lib.NonIgnorableImputerInfer_poly_reg_stand_alone(r.clone(),torch.ones(len(W),1),X,p)
    m.pg=IntPG(seed=seed+1000000)
    return m,r,W,seed
def stats(m,w):
    y=m.responses
    x=y[:,0]
    top=y[:,7]
    t=(top>.45).double()
    low=(x<=.25).double()
    high=(x>=.65).double()
    pl=w@low
    ph=w@high
    gap=(w*low)@t/pl-(w*high)@t/ph
    dx=x-w@x
    dy=top-w@top
    rho=(w@(dx*dy))/((w@dx.square())*(w@dy.square())).sqrt()
    u=m.xi-m.x_covs1@m.W_coeff_xi.T-m.eta@m.W_kappa.T
    score=(u[:,0]@m.eta[:,0])/math.sqrt(len(w))
    return [float(t@w),float((y[:,8]<.35).double()@w),float((y[:,16]<1.5).double()@w),
            float((y[:,12]<1.5).double()@w),float(pl),float(ph),float(gap),float(rho),float(score)]
labels='G18 G19 G26 G27 plow phigh gap corr score'.split()
@torch.no_grad()
def run(c,chain,nwarm=2000,keep=2000):
    t0=time.time()
    m,r,w,seed=init(c,chain)
    print('Diagnostic',c,'chain',chain,'N',len(r),'K',m.n_eta,'seed',seed,flush=True)
    print('Versions',torch.__version__,np.__version__,pd.__version__,polyagamma.__version__,flush=True)
    for j in range(nwarm):
        m.sample_eta()
        m.sample_xi()
        m.impute()
    print('warmup',nwarm,time.time()-t0,flush=True)
    out=[]
    for j in range(keep):
        m.impute()
        for h in range(10):
            m.sample_eta()
            m.sample_xi()
        if j%200==0:
            assert torch.equal(m.responses[~torch.isnan(r)],r[~torch.isnan(r)])
            assert torch.isfinite(m.responses).all()
            print('retained',j,'elapsed',time.time()-t0,flush=True)
        out.append(stats(m,w))
    assert np.isfinite(out).all()
    pd.DataFrame(out,columns=labels).to_csv(dest/(f'{c}_chain{chain}.csv'),index=False)
    print('Done',c,chain,keep,'elapsed',time.time()-t0,flush=True)
if __name__=='__main__':
    for chain in (1,2):
        run(sys.argv[1],chain)

