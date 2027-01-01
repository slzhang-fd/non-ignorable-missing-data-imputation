# Standard errors under the survey design and checks of the observed information for the saved ESS fits
# (Supplement D.6 and D.8). For each selected fit: Robins-Wang variances with respondents as independent draws
# and with strata and primary sampling units, the analysis without "don't know" answers, and eigenvalues and
# condition numbers of the observed information. No model is fitted and no imputation is drawn. Proportions use
# the fixed cutoffs of Supplement D.9; calibrated_cutpoints/calibrated_estimates.py gives the calibrated version.
#     python postprocess.py --root $REPRO --raw /path/to/ESS9e03_1.csv --out $REPRO/output/ess/design_and_information
#     (or as a Slurm array: PARTS=4 sbatch --array=0-3 postprocess.sh)
# Needs the saved fits in code/real_data/admissible_aic/res and the public ESS round 9 file, edition 3.1
# (strata, primary sampling units and reason codes). Output: post_*.csv and info_*.csv, one row per country,
# fit and quantity, in the original units (proportions, not percentages; G18 mean on its 0-8 scale).
from pathlib import Path
from collections import OrderedDict
import argparse, sys, io, pickle, json, os
import numpy as np
import pandas as pd
import torch

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)

BASE = ['top_income_unfair_G18','bottom_income_unfair_G19','equality_G26',
        'equity_G27','self_interest_gap','corr_income_topinfr']
KEYS = ['G18','G19','G26','G27','gap','corr','G18_D','G18_mean_S','G18_S']
class FitReader(pickle.Unpickler):
    def find_class(self,module,name):
        if (module,name)==('torch.storage','_load_from_bytes'):
            return lambda data:torch.load(io.BytesIO(data),map_location='cpu',weights_only=True)
        if (module,name)==('torch._utils','_rebuild_tensor_v2'):
            return torch._utils._rebuild_tensor_v2
        if (module,name)==('collections','OrderedDict'):
            return OrderedDict
        raise ValueError((module,name))

def align(root,raw_file,countries):
    df = pd.read_csv(root/'data/ess/response_xcov_data.csv')
    w = pd.read_csv(root/'data/ess/post_weights.csv')
    assert df.cntry.equals(w.cntry) and (w.pspweights>0).all()
    assert list(df.columns[[1,8,9,13,17]])==['hinctnta','topinfr','btminfr','sofrwrk','sofrdst']
    cols=['cntry','edition','pspwght','stratum','psu','evmar','evlvptn',
          'hhmmb','agea','eisced','health','mnactic','bthcld','gndr','brncntr']+list(df.columns[1:21])
    a=pd.read_csv(raw_file,usecols=list(set(cols)),low_memory=False)
    assert len(a)==49519 and len(df)==48577 and a.edition.nunique()==1
    assert not a[['cntry','stratum','psu','pspwght']].isna().any().any()
    keep=(a.hhmmb<77)&(a.agea<999)&a.eisced.isin(range(8))&a.health.between(1,5)&a.mnactic.between(1,9)
    for name in ['bthcld','gndr','brncntr']: keep&=a[name].isin([1,2])
    keep&=a.evlvptn.isin([1,2])|(a.evmar==1)
    a['keep']=keep
    d=a.loc[keep].reset_index(drop=True)
    assert d.cntry.equals(df.cntry.map(dict(enumerate(countries))))
    np.testing.assert_allclose(w.pspweights,d.pspwght.astype('float32'),rtol=0,atol=1e-6)
    # Verify the two editions and country-specific person order by checking all
    # response entries, the weights and the background covariates.
    for j,col in enumerate(df.columns[1:21]):
        x=d[col]
        if j==0: target=(x.where(x.between(1,10))-1)/10.
        elif j<5: target=x.where(x.between(0,10))/10.
        elif j<10:
            target=(x.where(x.between(-4,4))+4)/10.
            if col in ('netifr','occinfr'): target=target.mask(x==6,0)
        else: target=x.where(x.between(1,5))-1
        np.testing.assert_allclose(df[col],target,atol=1e-9,rtol=0,equal_nan=True)
    cov={'hhmmb':(d.hhmmb-1)/10,'agea':d.agea/100,'health':(d.health-1)/5,
         'mnactic':(d.mnactic==1).astype(float),'everpartner':((d.evlvptn==1)|(d.evmar==1)).astype(float),
         'netifrNA':(d.netifr==6).astype(float),'occinfrNA':(d.occinfr==6).astype(float)}
    for v in ['bthcld','gndr','brncntr']: cov[v]=d[v]-1
    for v,target in cov.items(): np.testing.assert_allclose(df[v],target,atol=1e-9,rtol=0)
    mismatch=~np.isclose(df.eisced,(d.eisced-1)/10)
    if str(a.edition.iloc[0])=='3.1':
        assert mismatch.sum()==9 and (d.loc[mismatch,'cntry']=='NO').all()
        assert (d.loc[mismatch,'eisced']==5).all() and np.isclose(df.eisced[mismatch],.2).all()
    else:
        assert str(a.edition.iloc[0])=='3.2' and not mismatch.any()
    return a, df, w.pspweights.to_numpy()

def psu_se(f,z):
    # z = n_domain x p with 1/n already included. Define all PSUs first.
    # Countries are processed individually. Full-sample rows outside the
    # analysis domain have zero linearized contribution, including whole PSUs.
    ok=f.keep.to_numpy()
    x=np.zeros((len(f),z.shape[1]))
    x[ok,:]=z
    psu_id,keys=pd.factorize(pd.MultiIndex.from_frame(f[['stratum','psu']]),sort=True)
    strata,slab=pd.factorize(keys.get_level_values(0),sort=True)
    totals=np.zeros((len(keys),x.shape[1]))
    np.add.at(totals,psu_id,x)
    sizes=np.bincount(strata)
    sums=np.zeros((len(slab),x.shape[1]))
    np.add.at(sums,strata,totals)
    diffs=totals-(sums/sizes[:,None])[strata,:]
    keep=sizes[strata]>1
    mult=sizes[strata][keep]/(sizes[strata][keep]-1)
    vi=np.sum(diffs[keep,:]**2*mult[:,None],axis=0)
    nh=(sizes>1).sum()
    single=int((sizes==1).sum())
    assert single==int(f.cntry.iloc[0]=='HU')
    # With one PSU use the mean contribution of the country's estimable strata.
    v=vi*len(sizes)/nh
    # Cross-check via an independent groupby/sample-variance implementation.
    q=pd.DataFrame(x).groupby([f.stratum.to_numpy(),f.psu.to_numpy()]).sum()
    h=q.groupby(level=0)
    v2=h.var(ddof=1).multiply(h.size(),axis=0).mean(axis=0)*len(sizes)
    np.testing.assert_allclose(v,v2.to_numpy(),atol=1e-15,rtol=1e-9)
    return np.sqrt(v),np.sqrt(vi),dict(nPSU=len(keys),nStrata=len(sizes),nSingle=single,
                                       nEmptyPSU=int((np.bincount(psu_id,weights=ok)==0).sum()))

def quantities(y,r,w,f):
    # y: M x n x 20. First pool moments then form ratios/correlations.
    x,g=y[:,:,0],y[:,:,7]
    p=(g>.45).astype(float)
    margins=[p,(y[:,:,8]<.35).astype(float),(y[:,:,16]<1.5).astype(float),(y[:,:,12]<1.5).astype(float)]
    def avg(v,wt=w): return float(v.mean(0) @ wt)
    est=[avg(v) for v in margins]
    u=[v-a for v,a in zip(margins,est)]
    def grp(ind,wt):
        q=avg(ind,wt)
        p1=avg(ind*p,wt)/q
        return p1,ind*(p-p1)/q
    def joint(wt):
        zl,ul=grp((x<=.25).astype(float),wt)
        zh,uh=grp((x>=.65).astype(float),wt)
        dx=x-avg(x,wt)
        dy=g-avg(g,wt)
        tx=dx/np.sqrt(avg(dx**2,wt))
        ty=dy/np.sqrt(avg(dy**2,wt))
        rho=avg(tx*ty,wt)
        return [zl-zh,rho],[ul-uh,tx*ty-.5*rho*(tx**2+ty**2)]
    ee,uu=joint(w)
    est+=ee
    u+=uu
    observed=np.isfinite(r[:,7]).astype(float)
    def contrasts(h,w):
        pr=observed@w
        a=avg(h,w*observed)/pr
        b=avg(h,w*(1-observed))/(1-pr)
        c=avg(h,w)
        ua=observed*(h-a)/pr
        ub=(1-observed)*(h-b)/(1-pr)
        assert abs((b-a)*(1-pr)-(c-a))<1e-11
        return [c-a,b-a],[h-c-ua,ub-ua]
    high,uh=contrasts(p,w)
    mean,um=contrasts(10*g,w)
    est += [high[0],mean[1],high[1]]
    u += [uh[0],um[1],uh[1]]
    # Item-specific deletion of "don't know" from denominators after
    # imputation. For both bivariate outcomes exclude it on either item.
    def renorm(keep):
        w0=w*keep.to_numpy()
        return w0/w0.sum()
    d=f.loc[f.keep]
    vals=[avg(v,renorm(d[name]!=8)) for name,v in zip(['topinfr','btminfr','sofrdst','sofrwrk'],margins)]
    vals+=joint(renorm((d.topinfr!=8)&(d.hinctnta!=88)))[0]
    # The two respondent/nonrespondent contrasts are not defined after
    # exclusion in countries with no remaining G18 nonrespondents.
    # Report the exclusion check only for the six scientific estimands.
    uv=np.stack(u,axis=2)
    np.testing.assert_allclose(w@uv.mean(axis=0),0,atol=1.e-11)
    return np.array(est),uv,np.array(vals)

def information(S,D,diag):
    # In the original coordinates D = S I_bar^{-1}. Solve in both
    # directions; only report a condition number where both are full rank.
    n,p=S.shape
    A,_,r,_=np.linalg.lstsq(S,D/n,rcond=None)
    I,_,rd,_=np.linalg.lstsq(D,S*n,rcond=None)
    out=dict(p=p,rank_S=int(r),rank_D=int(rd))
    if r!=p or rd!=p:
        return out
    err_A=np.linalg.norm(S@A*n-D)/np.linalg.norm(D)
    err_I=np.linalg.norm(D@I-n*S)/np.linalg.norm(n*S)
    diag_err=np.max(abs(np.diag(A)-diag))/np.max(abs(diag))
    mu=np.linalg.eigvalsh((I+I.T)/2)
    nu=np.linalg.eigvalsh((A+A.T)/2)
    ci=max(abs(mu))/min(abs(mu))
    ca=max(abs(nu))/min(abs(nu))
    out.update(cond_info=float(ci),cond_inverse=float(ca),negative=int((mu<0).sum()),
               negative_inverse=int((nu<0).sum()),err_A=float(err_A),err_I=float(err_I),
               diag_error=float(diag_err),relative_cond_diff=float(abs(ci-ca)/ca))
    return out

def onefit(path,f,w,raw,rep,code):
    with open(path,"rb") as fh:
        z=FitReader(fh).load()
    assert len(z)==11 and len(z[0])==len(z[1])==20
    ys,ss,s,d,lam,_,diag,_,_,param,r=z
    n,p=s.shape
    assert n==len(w) and p==param.numel() and s.dtype==d.dtype==torch.float64
    np.testing.assert_allclose(raw,r.numpy(),rtol=0,atol=1.e-10,equal_nan=True)
    y=torch.stack(ys).numpy()
    nt=np.isfinite(raw)
    assert np.isfinite(y).all() and np.all(y[:,nt]==raw[nt])
    D=d.numpy()
    S=s.numpy()
    np.testing.assert_allclose(lam.numpy(),D.T@D/n,atol=1.e-8,rtol=1.e-8)
    M=len(y)
    est,u,no_dk=quantities(y,raw,w,f)
    gamma=np.zeros((len(est),p))
    gamma_w=np.zeros_like(gamma)
    for t,sfull in zip(u,ss):
        diff=sfull.numpy()-S
        gamma+=t.T@diff/(M*n)
        gamma_w+=(t*w[:,None]).T@diff/M
    # Here w sums to 1 and the estimating functions already incorporate
    # the inverse bread (delta method). Unweighted first-stage influence D.
    direct=w[:,None]*u.mean(0)
    original=direct+D@gamma.T/n
    adjusted=direct+D@gamma_w.T/n
    original_se=np.linalg.norm(original,axis=0)
    iid_w_se=np.linalg.norm(adjusted,axis=0)
    # Independent scaling check with mean-one weights and expanded sandwich.
    g2=sum((t.T*(n*w))@(sfull.numpy()-S) for t,sfull in zip(u,ss))/(n*M)
    np.testing.assert_allclose(g2,gamma_w,rtol=1e-9,atol=1e-11)
    cross=direct.T@D@g2.T/n
    sandwich=direct.T@direct+g2@lam.numpy()@g2.T/n+cross+cross.T
    np.testing.assert_allclose(sandwich,adjusted.T@adjusted,rtol=2.e-8,atol=2.e-11)
    vd,vdrop,psu=psu_se(f,np.column_stack((adjusted,original)))
    design=vd[:len(est)]
    assert min(original_se)>0 and min(iid_w_se)>0 and min(design)>0
    fit=dict(country=code,rep=rep,n=n,raw_n=len(f),**psu,**information(S,D,diag.numpy().ravel()))
    records=[]
    for j,name in enumerate(KEYS):
        row=dict(country=code,rep=rep,outcome=name,estimate=est[j],se_original=original_se[j],
                se_weighted=iid_w_se[j],se_design=design[j],se_drop_singleton=vdrop[j],
                se_psu_only=vd[len(est)+j])
        if j<6: row['exclude_DK']=no_dk[j]
        records.append(row)
    return records,fit

def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('--root',type=Path,required=True,help='R2 replication directory containing data/ and code/')
    arg.add_argument('--raw',type=Path,required=True,help='ESS9 CSV with design and reason codes')
    arg.add_argument('--out',type=Path,required=True)
    arg.add_argument('--part',type=int,default=0)
    arg.add_argument('--parts',type=int,default=1)
    arg.add_argument('--only',default='',help='Comma-separated country codes for a smoke test')
    args=arg.parse_args()
    assert 0<=args.part<args.parts
    args.out.mkdir(exist_ok=True,parents=True)
    ref=pd.read_csv(args.root/'output/ess/sensitivity_K1/r24_estimates_long.csv')
    ref=ref.loc[ref.offset==0]
    cc=sorted(ref.country.unique())
    assert len(ref)==870 and len(cc)==29
    a,df,ww=align(args.root,args.raw,cc)
    dim=ref.groupby('country').K1.first().to_dict()
    assert ref.groupby('country').K1.nunique().eq(1).all()
    ref=ref.set_index(['country','rep','estimand'])
    assert ref.index.is_unique
    results,info=[],[]
    for i,c in enumerate(cc):
        if i%args.parts!=args.part or (args.only and c not in args.only.split(',')): continue
        f=a.loc[a.cntry==c].reset_index(drop=True)
        mask=df.cntry==i
        w=ww[mask]/ww[mask].sum()
        raw=df.loc[mask].iloc[:,1:21].to_numpy()
        for rep in range(5):
            file=args.root/'code/real_data/admissible_aic/res'/f'{c}_K{dim[c]}_1_rep{rep}.pkl'
            rs,ft=onefit(file,f,w,raw,rep,c)
            for j,key in enumerate(BASE):
                target=ref.loc[(c,rep,key)]
                np.testing.assert_allclose([rs[j]['estimate'],rs[j]['se_original']],
                  [target.estimate,target.se],rtol=2e-8,atol=1e-10,err_msg=f'{c} {rep} {key}')
            results+=rs
            info.append(ft)
        print('ok',c,dim[c],len(f),len(w),flush=True)
    if results:
        pd.DataFrame(results).to_csv(args.out/f'post_{args.part}.csv',index=False,float_format='%.16g')
        pd.DataFrame(info).to_csv(args.out/f'info_{args.part}.csv',index=False,float_format='%.16g')
if __name__=='__main__': main()
