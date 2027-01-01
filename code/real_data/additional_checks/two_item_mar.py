# Two-item analysis of F41 and G18 under ignorable missingness (Supplement D.4): a survey-weighted saturated
# 10 x 9 table per country, fitted by EM to the complete and the partially observed answers of this pair.
# Uses the ESS analysis files in data/ess and, for comparison, the complete-case and model-based results in
# output/ess. Runs on a laptop in a few seconds.
#     python two_item_mar.py
# Writes output/ess/additional_checks/two_item_MAR.csv.
from pathlib import Path
import argparse
import numpy as np
import pandas as pd


def table_fit(a, u, v, start, tol=1e-12):
    """EM with complete mass a, income-only mass u, G18-only mass v.

    The both-missing mass drops out of the observed-data criterion since its
    likelihood is sum(p) = 1. Frequencies are normalized within the remaining
    sample. We check monotonicity and the KKT score at the solution.
    """
    d = a.sum() + u.sum() + v.sum()
    a, u, v = a/d, u/d, v/d
    def loglik(p):
        return np.sum(a[a>0]*np.log(p[a>0])) + u@np.log(p.sum(1)) + v@np.log(p.sum(0))
    p=start/start.sum()
    prev=loglik(p)
    for it in range(1, 100001):
        im=u/p.sum(1)
        jm=v/p.sum(0)
        nxt=a+p*(im[:,None]+jm[None,:])
        val=loglik(nxt)
        assert np.isfinite(val) and val>=prev-1e-12
        step=np.sum(np.abs(nxt-p))
        p=nxt
        prev=val
        if step<tol:
            break
    else:
        raise ValueError('EM did not converge')
    # On normalized mass the Lagrange multiplier is 1. A global certificate
    # for the concave criterion is max(gradient) <= 1 + tolerance.
    g=np.divide(a,p,out=np.zeros_like(p),where=(a>0))+ (u/p.sum(1))[:,None] + (v/p.sum(0))[None,:]
    resid=np.max(g)-1.
    assert resid<1e-8 and np.allclose(p.sum(),1.) and np.all(p>=0.)
    return p,it,resid


def metrics(p):
    p=p/p.sum()
    x=np.arange(10)[:,None]
    y=np.arange(9)[None,:]
    mx=np.sum(p*x)
    my=np.sum(p*y)
    corr=np.sum(p*(x-mx)*(y-my))/np.sqrt(np.sum(p*(x-mx)**2)*np.sum(p*(y-my)**2))
    g=p[:3,5:].sum()/p[:3,:].sum()-p[7:,5:].sum()/p[7:,:].sum()
    return np.array([100*p[:,5:].sum(),my,100*p[:,4].sum(),100*g,corr,
                     100*p[:3,:].sum(),100*p[7:,:].sum()])


def check(project,out):
    archive=project
    d=pd.read_csv(archive/'data/ess/response_xcov_data.csv',usecols=['cntry','hinctnta','topinfr'])
    w=pd.read_csv(archive/'data/ess/post_weights.csv')
    assert len(d)==48577 and d.cntry.equals(w.cntry)
    d['w']=w.pspweights
    tab=pd.read_csv(archive/'output/ess/tables/nonresponse_decomposition_wide.csv').set_index('country_id')
    gap=pd.read_csv(archive/'output/ess/figures/self_interest_gap_forest_cc_vs_mnar_low02_high_07.csv').set_index('country')
    cor=pd.read_csv(archive/'output/ess/figures/correlation_family_income_and_topinfr.csv').set_index('country')
    assert d.groupby('cntry').size().size==29
    summary=[]
    for i,t in d.groupby('cntry'):
        c=tab.loc[i,'country']
        x=(t.hinctnta*10).fillna(10).round().astype(int)
        y=(t.topinfr*10).fillna(9).round().astype(int)
        assert x.between(0,10).all() and y.between(0,9).all()
        H=np.zeros((11,10))
        np.add.at(H,(x,y),t.w)
        H/=H.sum()
        a,u,v,both=H[:10,:9],H[:10,9],H[10,:9],H[10,9]
        # A category may occur only with the other item missing (G18=0 in NO).
        assert (a.sum(0)+v>0).all() and (a.sum(1)+u>0).all(),c
        assert np.isclose(1-a.sum(),gap.loc[c,'cc_exclusion_rate'])
        p,k,err=table_fit(a,u,v,np.ones_like(a))
        q,_,_=table_fit(a,u,v,a+.0001)
        assert np.max(abs(p-q))<1e-8
        cc,mar=metrics(a),metrics(p)
        observed=H[:,:9].sum(0)
        obs=observed/observed.sum()
        obsh=obs[5:].sum()
        assert np.isclose(obsh,tab.loc[i,'mu_obs_topinfr'])
        assert np.isclose(cc[3],100*gap.loc[c,'cc_estimate'])
        assert np.isclose(cc[4],cor.loc[c,'cc_estimate'])
        # Expected contribution among G18 missing with F41 present and both missing.
        miss=(u@(p/p.sum(1,keepdims=True))+both*p.sum(0))/(u.sum()+both)
        assert np.allclose(p.sum(0),observed+(u.sum()+both)*miss,atol=2e-10,rtol=0)
        yobs=obs@np.arange(9)
        ymis=miss@np.arange(9)
        summary.append(dict(country=c,N=len(t),n_CC=int(((x!=10)&(y!=9)).sum()),
            empty_CC_cells=int((a==0).sum()),EM_steps=k,score_excess=err,max_start_diff=np.max(abs(p-q)),
            G18_obs_pct=100*obsh,G18_MAR_pct=mar[0],G18_R2_pct=100*tab.loc[i,'mu_pop_topinfr'],
            G18_obs_fair_pct=100*obs[4],G18_MAR_fair_pct=mar[2],
            G18_MAR_S_pp=100*(miss[5:].sum()-obsh),G18_R2_S_pp=100*tab.loc[i,'selection_contrast_topinfr'],
            G18_MAR_D_pp=mar[0]-100*obsh,G18_R2_D_pp=100*tab.loc[i,'cc_distortion_topinfr'],
            G18_mean_obs=yobs,G18_mean_MAR=mar[1],G18_mean_MAR_mis=ymis,G18_mean_MAR_S=ymis-yobs,
            gap_CC_pp=cc[3],gap_MAR_pp=mar[3],gap_R2_pp=100*gap.loc[c,'mi_estimate'],
            corr_CC=cc[4],corr_MAR=mar[4],corr_R2=cor.loc[c,'mi_estimate'],
            low_MAR_pct=mar[5],high_MAR_pct=mar[6]))
    r=pd.DataFrame(summary).set_index('country').sort_index()
    out.mkdir(parents=True,exist_ok=True)
    r.to_csv(out/'two_item_MAR.csv',float_format='%.12g')
    print('Weighted two-item observed-data likelihood, 10 x 9 table, N =',r.N.sum())
    print('Largest convergence residuals',r.score_excess.max(),r.max_start_diff.max())
    print('Minimum, median and maximum number of zero complete cells',
          r.empty_CC_cells.min(),r.empty_CC_cells.median(),r.empty_CC_cells.max())
    print('Countries with positive gap, negative correlation, mean CC minus gap and mean |rCC| minus |r|')
    for v in ['CC','MAR','R2']:
        print(v,int((r['gap_'+v+'_pp']>0).sum()),int((r['corr_'+v]<0).sum()),
              (r.gap_CC_pp-r['gap_'+v+'_pp']).mean(),(r.corr_CC.abs()-r['corr_'+v].abs()).mean())
    print('All countries equally weighted. Differences in pp except raw G18 means and correlations.')
    print(pd.DataFrame({'min':r.min(),'median':r.median(),'max':r.max(),'mean':r.mean()}).round(5).to_string())
    print('Bulgaria',r.loc['BG'].round(6).to_dict())
    print('Positive gap under all three',int((r[['gap_CC_pp','gap_MAR_pp','gap_R2_pp']]>0).all(axis=1).sum()))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--project',type=Path,default=Path(__file__).resolve().parents[3],help='root of the reproducibility materials')
    ap.add_argument('--out',type=Path,default=Path(__file__).resolve().parents[3]/'output/ess/additional_checks')
    args=ap.parse_args()
    check(args.project,args.out)
