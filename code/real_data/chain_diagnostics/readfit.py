# Readers for the saved ESS fits of Iceland and Italy (Supplement D.8). Run from the root of the materials:
#     python code/real_data/chain_diagnostics/readfit.py param     # parameter estimates for chain_check.py
#     python code/real_data/chain_diagnostics/readfit.py compare   # Robins-Wang and Rubin variances, five fits
#     python code/real_data/chain_diagnostics/readfit.py numeric   # condition numbers of the observed information
# Needs the saved fits in code/real_data/admissible_aic/res. Proportions in compare and numeric use the fixed
# cutoffs of Supplement D.9; Table S10 is produced by calibrated_cutpoints/calibrated_estimates.py.
import os, io, sys, json, pickle, re
from collections import OrderedDict
from pathlib import Path
import numpy as np
import torch
import pandas as pd
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
class FitReader(pickle.Unpickler):
    def find_class(self,module,name):
        if (module,name)==('torch.storage','_load_from_bytes'):
            return lambda data:torch.load(io.BytesIO(data),map_location='cpu',weights_only=True)
        if (module,name)==('torch._utils','_rebuild_tensor_v2'):
            return torch._utils._rebuild_tensor_v2
        if (module,name)==('collections','OrderedDict'):
            return OrderedDict
        raise ValueError((module,name))
aic=Path('code/real_data/admissible_aic/res')
dd=pd.read_csv("data/ess/response_xcov_data.csv")
ww=pd.read_csv("data/ess/post_weights.csv")
assert np.array_equal(dd.cntry.values,ww.iloc[:,0].values)
assert list(dd.columns[[1,8,9,13,17]])==['hinctnta','topinfr','btminfr','sofrwrk','sofrdst']
country_id={"IS":16,"IT":17}
def load(p):
    with p.open("rb") as f: ans=FitReader(f).load()
    assert len(ans)==11
    assert len(ans[0])==len(ans[1])==20
    return ans
def select(c,rep):
    # The smallest K1 file on the R2 grid is the selected model.
    assert c in ('IS','IT') and 0<=rep<=4
    k={'IS':1,'IT':5}[c]
    return aic/f"{c}_K{k}_1_rep{rep}.pkl"
def data(c):
    j=country_id[c]
    w=torch.tensor(ww.loc[dd.cntry==j].values[:,1])
    r=torch.tensor(dd.loc[dd.cntry==j].values[:,1:21])
    return w/w.sum(),r
def get_params():
    for c in ('IS','IT'):
        # The countrywise minima of the observed-information condition numbers
        # across the five archived fits. Replicate identifiers start at zero.
        p=select(c,{'IS':2,'IT':1}[c])
        d=load(p)
        w,r=data(c)
        torch.testing.assert_close(d[10],r,equal_nan=True)
        print(json.dumps(dict(country=c,file=p.name,n=len(w),p=len(d[9]),params=d[9].tolist()),allow_nan=False),flush=True)
if __name__=="__main__" and sys.argv[1]=="param": get_params()

def targets(all_y,w,pooled):
    # Y has dimensions copies x people x variables. Return estimates and
    # complete-data influence functions before the normalized weights.
    def avg(v):
        av=(v@w).unsqueeze(-1)
        return av.mean(0,keepdim=True) if pooled else av
    x=all_y[:,:,0]
    y=all_y[:,:,7]
    top=(y>.45).double()
    marg=[top,(all_y[:,:,8]<.35).double(),(all_y[:,:,16]<1.5).double(),(all_y[:,:,12]<1.5).double()]
    est=[avg(v) for v in marg]
    inf=[v-t for v,t in zip(marg,est)]
    lo=(x<=.25).double()
    hi=(x>=.65).double()
    p=avg(lo*top)/avg(lo)
    q=avg(hi*top)/avg(hi)
    est.append(p-q)
    inf.append(lo*(top-p)/avg(lo)-hi*(top-q)/avg(hi))
    dx=x-avg(x)
    dy=y-avg(y)
    tx=dx/avg(dx.square()).sqrt()
    ty=dy/avg(dy.square()).sqrt()
    rho=avg(tx*ty)
    est.append(rho)
    inf.append(tx*ty-.5*rho*(tx.square()+ty.square()))
    return torch.cat(est,dim=1),torch.stack(inf,dim=2)
def compare(c,rep):
    w,r=data(c)
    f=select(c,rep)
    ys,ss,S,D,lam,_,_,_,_,phat,raw=load(f)
    torch.testing.assert_close(raw,r,equal_nan=True)
    n=len(w)
    M=len(ys)
    y=torch.stack(ys)
    assert torch.isfinite(y).all()
    assert torch.equal(y[:,r.isfinite()],r[r.isfinite()].expand(M,-1))
    torch.testing.assert_close(lam,D.T@D/n)
    q,u=targets(y,w,False)
    qm,um=targets(y,w,True)
    # Separate delta-method complete-data covariance for each copy.
    within=(u*w[None,:,None]).square().sum(1).mean(0)
    between=q.var(0,unbiased=True)
    naive=(within+(1+1/M)*between).sqrt()
    # Same weighted estimating-equation sandwich as in the R2 analysis.
    k=sum(z.T@(s-S) for z,s in zip(um,ss))/(n*M)
    direct=w[:,None]*um.mean(0)
    param=(D@k.T)/n
    rw=(direct+param).square().sum(0).sqrt()
    check=direct.T@direct+(k@lam@k.T)/n+(param.T@direct+direct.T@param)
    torch.testing.assert_close(rw**2,check.diag())
    assert torch.isfinite(rw).all() and torch.isfinite(naive).all()
    out=[]
    for j,name in enumerate(('G18','G19','G26','G27','gap','corr')):
        out.append([float(qm[0,j]),float(q[:,j].mean()),float(naive[j]),float(rw[j]),float(within[j]),float(between[j])])
    return np.array(out)
if __name__=="__main__" and sys.argv[1]=="compare":
    for c in ('IS','IT'):
        vals=np.stack([compare(c,rep) for rep in range(5)])
        for j,name in enumerate(('G18','G19','G26','G27','gap','corr')):
            q,avgq,naive,rw,within,between=vals[:,j,:].T
            print(json.dumps(dict(country=c,endpoint=name,M=20,fits=5,
                          pooled=q.mean(),avg_q=avgq.mean(),
                          naive=np.median(naive),rw=np.median(rw),
                          min_rw=rw.min(),max_rw=rw.max(),
                          within=np.median(within),between=np.median(between)),
                          allow_nan=False),flush=True)

# Run after readfit.py, against the archived R2 files. No refit or writes on HPC.
# The information calculation uses only S, D and the stored diagonal for verification.
def numeric_fit(c,rep):
    w,raw=data(c)
    y,ss,s,d,lam,_,stored_diagonal,_,_,params,r=load(select(c,rep))
    torch.testing.assert_close(raw,r,equal_nan=True)
    n,p=s.shape
    assert n==len(w) and p==params.numel()
    torch.testing.assert_close(lam,d.T@d/n)
    assert s.dtype==torch.float64 and d.dtype==torch.float64
    S=s.numpy()
    D=d.numpy()
    diag=stored_diagonal.numpy()
    # D=n*S*I^{-1} with I the TOTAL observed information (Louis estimate).
    # Obtain inverse information A via SVD least squares and estimate I independently
    # by D I = n S. Do not form the normal equations.
    A,_,rank,sval=np.linalg.lstsq(S,D/n,rcond=None)
    I,_,rd,sd=np.linalg.lstsq(D,S*n,rcond=None)
    err_diag=float(np.max(abs(np.diag(A)-diag)))
    resid=float(np.linalg.norm(S@A*n-D)/np.linalg.norm(D))
    asym_A=float(np.linalg.norm(A-A.T)/np.linalg.norm(A))
    asym_I=float(np.linalg.norm(I-I.T)/np.linalg.norm(I))
    A=(A+A.T)/2
    I=(I+I.T)/2
    ev,vec=np.linalg.eigh(A)
    mu=np.linalg.eigvalsh(I)
    assert rank==rd==p and np.isfinite(ev).all() and np.isfinite(mu).all(), (c,rep,rank,rd,p,err_diag,asym_A)
    cond=np.max(abs(ev))/np.min(abs(ev))
    cond2=np.max(abs(mu))/np.min(abs(mu))
    f=1/np.sqrt(np.abs(np.diag(I)))
    scaled=f[None,:]*I*f[:,None]
    cond_scaled=np.linalg.cond(scaled)
    mean_score=np.linalg.norm(S.mean(axis=0))
    score_rms=np.sqrt(np.mean((S.sum(axis=0)/np.linalg.norm(S,axis=0))**2))
    row=dict(country=c,rep=rep,fit=rep+1,N=n,p=p,rank_S=int(rank),rank_D=int(rd),
        cond_S=sval[0]/sval[-1],cond_D=sd[0]/sd[-1],cond_info=cond,
        cond_check=cond2,cond_scaled=cond_scaled,neg_eigs=int(sum(mu<0)),
        min_abs_eig=min(abs(mu)),max_abs_eig=max(abs(mu)),min_eig=mu[0],
        min_abs_eig_per_unit=min(abs(mu))/n,mean_score_norm=mean_score,
        normalized_score_rms=score_rms,diag_max_abs_error=err_diag,
        relative_residual=resid,rel_asym_A=asym_A,rel_asym_I=asym_I)
    # SE checks are descriptive and play no part in ranking the fits.
    ym=torch.stack(y)
    assert torch.equal(ym[:,raw.isfinite()],raw[raw.isfinite()].expand(len(y),-1))
    qm,um=targets(ym,w,True)
    q,u=targets(ym,w,False)
    B=q.var(0,unbiased=True)
    R=((u*w[None,:,None]).square().sum(1).mean(0)+(1+1/len(y))*B).sqrt().numpy()
    k=(sum(z.T@(v-s) for z,v in zip(um,ss))/(n*len(y))).numpy()
    direct=(w[:,None]*um.mean(0)).numpy()
    par=D@k.T/n
    solved=S@np.linalg.solve(I,k.T)
    rw=np.linalg.norm(direct+par,axis=0)
    sc=np.linalg.norm(direct+solved,axis=0)
    se_diff=np.max(np.abs(rw-sc))
    row['max_se_solve_diff']=se_diff
    for j,name in enumerate(('G18','G19','G26','G27','gap','corr')):
        unit=1 if name=='corr' else 100
        row[name+'_est']=float(qm[0,j])*unit
        row[name+'_rw']=rw[j]*unit
        row[name+'_rubin']=R[j]*unit
        row[name+'_direct']=np.linalg.norm(direct[:,j])*unit
        row[name+'_param']=np.linalg.norm(par[:,j])*unit
        row[name+'_cross2']=2*(direct[:,j]@par[:,j])*unit**2
    # Sensitivity diagnostic only, in the original fitted coordinates.
    # Project the G18 parameter term onto the eigenvector with largest
    # |inverse-information eigenvalue|. The terms need not be orthogonal in
    # observation space, so this is not an additive variance partition.
    j=np.argmax(np.abs(ev))
    v=vec[:,j]
    mode=(S@v)*(ev[j]*(v@k[0]))
    rest=par[:,0]-mode
    row['weakest_eigenvalue']=1./ev[j]
    row['G18_weakest_norm']=np.linalg.norm(mode)*100
    row['G18_other_norm']=np.linalg.norm(rest)*100
    row['G18_mode_check']=np.linalg.norm(direct[:,0]+rest)*100
    row['diag_max_rel_error']=np.max(abs(np.diag(A)-diag))/np.max(abs(diag))
    assert np.isclose(cond,cond2,rtol=1.e-7)
    assert resid<1.e-8 and row['diag_max_rel_error']<1.e-8
    assert se_diff<1.e-8
    print(json.dumps(row,allow_nan=False),flush=True)
if __name__=='__main__' and sys.argv[1]=='numeric':
    for c in ['IT','IS']:
        for rep in range(5):
            numeric_fit(c,rep)

