# Checks on the estimated observed information of the ESS fits (Supplement D.8): for every saved fit of the
# selected models, eigenvalues of the information after scaling to unit diagonal, and standard errors when
# small eigenvalues are dropped or the information is replaced by the outer product of the observed scores.
# Reads the saved fits in admissible_aic/res; no model is fitted and no imputation is drawn. Proportions use the
# fixed cutoffs of Supplement D.9; the standard errors quoted in D.8 for calibrated cutpoints are the columns
# se_score, se_pos, se_t1e3 and se_rubin written by calibrated_cutpoints/calibrated_estimates.py.
#     python information_checks.py > ../../../output/ess/design_and_information/information_checks_by_fit.csv
# Optional: --countries IT,IS
from pathlib import Path
from collections import OrderedDict
import io, csv, sys, pickle, argparse
import numpy as np
import pandas as pd
import torch
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
root=Path(__file__).resolve().parents[3]
targets=['G18','G19','G26','G27','gap','corr','G18_D','G18_mean_S','G18_S']
keys=['top_income_unfair_G18','bottom_income_unfair_G19','equality_G26',
      'equity_G27','self_interest_gap','corr_income_topinfr']
class FitReader(pickle.Unpickler):
    def find_class(self,module,name):
        if (module,name)==('torch.storage','_load_from_bytes'):
            return lambda data:torch.load(io.BytesIO(data),map_location='cpu',weights_only=True)
        if (module,name)==('torch._utils','_rebuild_tensor_v2'):
            return torch._utils._rebuild_tensor_v2
        if (module,name)==('collections','OrderedDict'):
            return OrderedDict
        raise ValueError((module,name))

def influence(y,r,w):
    x,g=y[:,:,0],y[:,:,7]
    p=(g>.45).astype(float)
    margins=[p,(y[:,:,8]<.35).astype(float),(y[:,:,16]<1.5).astype(float),(y[:,:,12]<1.5).astype(float)]
    def avg(v,wt=w): return float(v.mean(0) @ wt)
    est=[avg(v) for v in margins]
    u=[v-a for v,a in zip(margins,est)]
    def grp(ind):
        q=avg(ind)
        p1=avg(ind*p)/q
        return p1,ind*(p-p1)/q
    zl,ul=grp((x<=.25).astype(float))
    zh,uh=grp((x>=.65).astype(float))
    dx=x-avg(x)
    dy=g-avg(g)
    tx=dx/np.sqrt(avg(dx**2))
    ty=dy/np.sqrt(avg(dy**2))
    rho=avg(tx*ty)
    est.extend([zl-zh,rho])
    u.extend([ul-uh,tx*ty-.5*rho*(tx**2+ty**2)])
    observed=np.isfinite(r[:,7]).astype(float)
    def contrasts(h):
        pr=observed@w
        a=avg(h,w*observed)/pr
        b=avg(h,w*(1-observed))/(1-pr)
        c=avg(h)
        ua=observed*(h-a)/pr
        ub=(1-observed)*(h-b)/(1-pr)
        return [c-a,b-a],[h-c-ua,ub-ua]
    high,uh=contrasts(p)
    mean,um=contrasts(10*g)
    est += [high[0],mean[1],high[1]]
    u += [uh[0],um[1],uh[1]]
    uv=np.stack(u,axis=2)
    return np.array(est),uv

def sym(X): return (X+X.T)/2
norm=lambda h: np.linalg.norm(h,axis=0)

def check(path,raw,w,c,rep,ref):
    with open(path,'rb') as fh:
        bundle=FitReader(fh).load()
    ys,ss,s,d,lam,_,diag,_,_,param,r=bundle
    assert len(bundle)==11 and len(ys)==len(ss)==20
    S=s.numpy(); D=d.numpy()
    n,p=S.shape
    assert n==len(w) and p==param.numel()
    np.testing.assert_allclose(raw,r.numpy(),rtol=0,atol=1e-10,equal_nan=True)
    y=torch.stack(ys).numpy()
    M=len(y)
    est,u=influence(y,raw,w)
    G=np.zeros((len(est),p))
    for t,sfull in zip(u,ss):
        G+=t.T@(sfull.numpy()-S)/(M*n)
    base=w[:,None]*u.mean(0)
    H=base+D@G.T/n
    orig=norm(H)
    # (1) Rubin's rules on the same 20 completed datasets (parameters held at the estimate)
    qm=[];wm=[]
    for m in range(M):
        e1,u1=influence(y[m:m+1],raw,w)
        qm.append(e1); wm.append(((w[:,None]*u1[0])**2).sum(0))
    qm=np.array(qm); wm=np.array(wm)
    Wbar=wm.mean(0); B=qm.var(0,ddof=1)
    rubin=np.sqrt(Wbar+(1+1/M)*B)
    # (2) information replaced by the outer product of the observed scores, S'S/n
    Q,R=np.linalg.qr(S)
    opg=norm(base+Q@np.linalg.solve(R.T,G.T))
    Sc=S-S.mean(0)
    Qc,Rc=np.linalg.qr(Sc)
    opg_c=norm(base+Qc@np.linalg.solve(Rc.T,G.T))
    # score statistic at the estimate: g'(S'S)^{-1}g with g the total observed score
    one=np.ones(n)
    score_stat=float(np.sum((Q.T@one)**2))
    # spectrum of the saved (Louis) information, raw and after diagonal scaling
    I,_,rank,_=np.linalg.lstsq(D,S,rcond=None)
    I=sym(I)
    val=np.linalg.eigvalsh(I)
    f=1/np.sqrt(np.abs(np.diag(I)))
    vs,Vs=np.linalg.eigh(I*f[:,None]*f[None,:])
    js=np.diag(S.T@S/n); fj=1/np.sqrt(js)
    vj=np.linalg.eigvalsh((S.T@S/n)*fj[:,None]*fj[None,:])
    # (3) diagnostic: drop directions of the scaled information with |eigenvalue| below tol * largest
    trunc={}
    SF=S*f[None,:]; GF=G*f[None,:]
    for tol in (1e-4,1e-3,1e-2):
        k=np.abs(vs)>tol*np.abs(vs).max()
        trunc[tol]=(norm(base+((SF@Vs[:,k])/vs[k])@(GF@Vs[:,k]).T/n),int((~k).sum()))
    hfull=base+((SF@Vs)/vs)@(GF@Vs).T/n
    assert np.max(norm(hfull-H)/orig)<1e-4, np.max(norm(hfull-H)/orig)
    # generalized eigenvalues of (I, S'S/n): equal to 1 under the information identity
    A=np.linalg.solve(R.T,np.linalg.solve(R.T,I).T)*n   # R^{-T} I R^{-1} * n
    ge=np.linalg.eigvalsh(sym(A))
    for j,name in enumerate(targets):
        if j<6:
            row=ref.loc[(c,rep,keys[j])]
            np.testing.assert_allclose([est[j],orig[j]],[row.estimate,row.se],rtol=2e-8,atol=1e-10)
        yield dict(country=c,fit=rep+1,quantity=name,N=n,p=p,estimate=est[j],se=orig[j],
                   se_direct=norm(base)[j],se_rubin=rubin[j],rubin_within=np.sqrt(Wbar[j]),rubin_between=np.sqrt(B[j]),
                   se_opg=opg[j],se_opg_centered=opg_c[j],
                   se_t1e4=trunc[1e-4][0][j],drop_t1e4=trunc[1e-4][1],se_t1e3=trunc[1e-3][0][j],drop_t1e3=trunc[1e-3][1],
                   se_t1e2=trunc[1e-2][0][j],drop_t1e2=trunc[1e-2][1],
                   negative=int((val<0).sum()),cond_raw=np.abs(val).max()/np.abs(val).min(),
                   cond_scaled=np.abs(vs).max()/np.abs(vs).min(),cond_opg_scaled=vj.max()/vj.min(),
                   min_scaled=vs.min(),absmin_scaled=np.abs(vs).min(),max_scaled=vs.max(),
                   ge_min=ge.min(),ge_absmin=np.abs(ge).min(),ge_q10=np.quantile(ge,.1),ge_median=np.median(ge),ge_q90=np.quantile(ge,.9),ge_max=ge.max(),
                   score_stat=score_stat)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--countries',default='')
    args=parser.parse_args()
    ref=pd.read_csv(root/'output/ess/sensitivity_K1/r24_estimates_long.csv')
    ref=ref.loc[ref.offset==0]
    cc=sorted(ref.country.unique())
    assert len(ref)==870 and len(cc)==29
    w0=pd.read_csv(root/'data/ess/post_weights.csv')
    x=pd.read_csv(root/'data/ess/response_xcov_data.csv')
    assert len(x)==48577 and x.cntry.equals(w0.cntry)
    dim=ref.groupby('country').K1.first().to_dict()
    ref=ref.set_index(['country','rep','estimand'])
    wtr=None
    for i,c in enumerate(cc):
        if args.countries and c not in args.countries.split(','):continue
        take=x.cntry==i
        raw=x.loc[take].iloc[:,1:21].to_numpy()
        w=w0.loc[take,'pspweights'].to_numpy()
        w=w/w.sum()
        for rep in range(5):
            file=root/'code/real_data/admissible_aic/res'/f'{c}_K{dim[c]}_1_rep{rep}.pkl'
            for row in check(file,raw,w,c,rep,ref):
                if wtr is None:
                    wtr=csv.DictWriter(sys.stdout,fieldnames=row.keys(),lineterminator='\n')
                    wtr.writeheader()
                wtr.writerow(row)
            sys.stdout.flush()
        print('Verified',c,file=sys.stderr,flush=True)
if __name__=='__main__':
    main()
