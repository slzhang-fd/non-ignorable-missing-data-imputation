# Numbers quoted in Sections 6.1 to 6.3 and Supplement D.2 to D.9 for the analysis with calibrated cutpoints
# (tag cal) and, for comparison, with the fixed cutoffs of Supplement D.9 (tag fix). Runs on a laptop.
#     python text_numbers.py
# Input: calib_long.csv and calib_extra.csv (calibrated_estimates.py), the complete-case columns of
# output/ess/figures/*.csv and output/ess/additional_checks/two_item_MAR.csv.
import pandas as pd, numpy as np
from statistics import NormalDist
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; ESS=ROOT/'output/ess'; OUT=ESS/'calibrated_cutpoints'
pd.set_option('display.width',250)
L=pd.read_csv(OUT/'calib_long.csv'); X=pd.read_csv(OUT/'calib_extra.csv')
SE=[c for c in L.columns if c.startswith('se_')]
def agg(d):
    g=d.groupby(['country','quantity']); o=g[SE].median(); o['estimate']=g.estimate.mean(); o['dk']=g.exclude_DK.mean()
    o['rw_min']=g.se_rw.min(); o['rw_max']=g.se_rw.max(); o['est_min']=g.estimate.min(); o['est_max']=g.estimate.max(); return o.reset_index()
T={(o,t):agg(L[(L.offset==o)&(L.tag==t)]) for o in (0,1,2) for t in ('fix','cal')}
def q(o,t,name): return T[(o,t)][T[(o,t)].quantity==name].set_index('country')
z95=NormalDist().inv_cdf(.975); zb=NormalDist().inv_cdf(1-.025/29)
P=str(ESS/'figures')+'/'
cc18=pd.read_csv(P+'top_income.csv').set_index('country'); cc19=pd.read_csv(P+'bottom_income.csv').set_index('country'); ccg=pd.read_csv(P+'self_interest_gap_forest_cc_vs_mnar_low02_high_07.csv').set_index('country')
for t in ('fix','cal'):
    print('=================',t)
    g18=q(0,t,'G18'); g19=q(0,t,'G19'); gap=q(0,t,'gap'); 
    print('G18: mean %.2f min %.2f (%s) max %.2f (%s); 2nd max %s'%(100*g18.estimate.mean(),100*g18.estimate.min(),g18.estimate.idxmin(),100*g18.estimate.max(),g18.estimate.idxmax(),(100*g18.estimate.nlargest(3)).round(2).to_dict()))
    d=100*(g18.estimate-cc18.cc_estimate); print('G18 MI-CC: max abs %.2f (%s); MI>CC in %d; mean %.3f'%(d.abs().max(),d.abs().idxmax(),(d>0).sum(),d.mean()))
    d=100*(g19.estimate-cc19.cc_estimate); print('G19: mean %.2f; MI-CC max abs %.2f (%s)'%(100*g19.estimate.mean(),d.abs().max(),d.abs().idxmax()))
    print('gap: mean %.2f median %.2f min %.2f max %.2f positive %d ; in 5-20: %d'%(100*gap.estimate.mean(),100*gap.estimate.median(),100*gap.estimate.min(),100*gap.estimate.max(),(gap.estimate>0).sum(),((gap.estimate>.05)&(gap.estimate<.20)).sum()))
    for v in ('rw','wd','design','score','pos'):
        zz=gap.estimate.abs()/gap['se_'+v]; print('   gap se_%s: pointwise %d %s ; Bonferroni %d %s'%(v,(zz>z95).sum(),list(zz.index[zz<=z95]),(zz>zb).sum(),list(zz.index[(zz<=zb)])))
    print('   LT gap %.2f se %.2f'%(100*gap.estimate['LT'],100*gap.se_rw['LT']))
    for o in (0,1,2):
        go=q(o,t,'gap'); d=100*(ccg.cc_estimate-go.estimate); k=X[(X.offset==0)].groupby('country').K1.first()>1
        zz=go.estimate.abs()/go.se_rw
        print('   offset %d: CC-MI gap mean %.2f (K1>1: %.2f, n=%d); CC>MI in %d; positive %d; pointwise sig %d; mean gap %.2f'%(o,d.mean(),d[k].mean(),k.sum(),(d>0).sum(),(go.estimate>0).sum(),(zz>z95).sum(),100*go.estimate.mean()))
    # K1 sensitivity: changes
    for o in (1,2):
        mx=max((100*(q(o,t,n).estimate-q(0,t,n).estimate).abs()).max() for n in ('G18','G19','G26','G27'))
        sh={n:((q(o,t,n).estimate-q(0,t,n).estimate).abs()/q(0,t,n).se_rw).max() for n in ('gap','corr')}
        rat={n:(q(o,t,n).se_rw/q(0,t,n).se_rw) for n in ('G26','G27','G18','G19','gap','corr')}
        big=pd.concat(rat,axis=1); 
        print('   offset %d: max change four proportions %.2f pp; max shift in SE: gap %.2f corr %.2f; median SE ratio %s; countries with ratio>1.5 for some quantity %d'%(o,mx,sh['gap'],sh['corr'],{n:round(v.median(),3) for n,v in rat.items()},(big>1.5).any(axis=1).sum()))
    print('   Italy SE ratio offset2/0: G26 %.2f G18 %.2f'%(q(2,t,'G26').se_rw['IT']/q(0,t,'G26').se_rw['IT'],q(2,t,'G18').se_rw['IT']/q(0,t,'G18').se_rw['IT']))
    # DK exclusion
    print('DK: G18 %.2f -> %.2f ; G19 %.2f -> %.2f; gap %.2f -> %.2f (positive %d, same set %s); corr %.3f -> %.3f'%(100*g18.estimate.mean(),100*g18.dk.mean(),100*g19.estimate.mean(),100*g19.dk.mean(),100*gap.estimate.mean(),100*gap.dk.mean(),(gap.dk>0).sum(),set(gap.index[gap.dk>0])==set(gap.index[gap.estimate>0]),q(0,t,'corr').estimate.mean(),q(0,t,'corr').dk.mean()))
    # design ratios
    for n in ('G18','G19','G26','G27','gap','corr','G18_D','G18_S','G19_S'):
        a=q(0,t,n); r=a.se_design/a.se_rw; print('   design/original %s: median %.3f [%.2f, %.2f]; wd/original median %.3f'%(n,r.median(),r.min(),r.max(),(a.se_wd/a.se_rw).median()))
    # score ratios
    six=['G18','G19','G26','G27','gap','corr']
    R=pd.concat({n:q(0,t,n).se_rw/q(0,t,n).se_score for n in six},axis=1)
    print('score: Italy ratios',R.loc['IT'].round(2).to_dict(),'; others range %.2f-%.2f median %.2f'%(R.drop('IT').min().min(),R.drop('IT').max().max(),np.median(R.drop('IT').values)))
    for n in ('gap','corr'):
        a=q(0,t,n); print('   %s score-based: pointwise %d (same set as rw: %s); Bonferroni rw %d score %d design %d; changed %s / %s'%(n,(a.estimate.abs()>z95*a.se_score).sum(),set(a.index[a.estimate.abs()>z95*a.se_score])==set(a.index[a.estimate.abs()>z95*a.se_rw]),(a.estimate.abs()>zb*a.se_rw).sum(),(a.estimate.abs()>zb*a.se_score).sum(),(a.estimate.abs()>zb*a.se_design).sum(),list(a.index[(a.estimate.abs()>zb*a.se_rw)!=(a.estimate.abs()>zb*a.se_score)]),list(a.index[(a.estimate.abs()>zb*a.se_rw)!=(a.estimate.abs()>zb*a.se_design)])))
        print('   %s design pointwise %d same set %s; pos-eig pointwise %d Bonf %d'%(n,(a.estimate.abs()>z95*a.se_design).sum(),set(a.index[a.estimate.abs()>z95*a.se_design])==set(a.index[a.estimate.abs()>z95*a.se_rw]),(a.estimate.abs()>z95*a.se_pos).sum(),(a.estimate.abs()>zb*a.se_pos).sum()))
    v=pd.concat([q(0,t,n) for n in six]); ch=100*(v.se_pos/v.se_rw-1).abs(); print('pos-eigen: 174 median %.2f max %.1f'%(ch.median(),ch.max()), v.loc[ch==ch.max(),'quantity'].to_dict())
    # Table S10
    for n in six:
        sc=1 if n=='corr' else 100; a=q(0,t,n)
        print('   S10 %-5s'%n,' | '.join('%s RW %.4g Rubin %.4g Score %.4g range %.4g-%.4g'%(c,sc*a.se_rw[c],sc*a.se_rubin[c],sc*a.se_score[c],sc*a.rw_min[c],sc*a.rw_max[c]) for c in ('IS','IT')))
    it=L[(L.offset==0)&(L.tag==t)&(L.country=='IT')&(L.quantity=='G18')]; print('IT G18 est range %.2f-%.2f; RW %.2f-%.2f; score %.2f-%.2f'%(100*it.estimate.min(),100*it.estimate.max(),100*it.se_rw.min(),100*it.se_rw.max(),100*it.se_score.min(),100*it.se_score.max()))
    # shares
    x=X[X.offset==0].groupby('country').mean(numeric_only=True)
    print('share high: obs %.2f after %.2f ; low: after %.2f; high fell in %d rose in %d'%(100*x[[f'obs_F41_cat{k}' for k in (7,8,9)]].sum(axis=1).mean(),100*x[t+'_share_high'].mean(),100*x[t+'_share_low'].mean(),(x[t+'_share_high']<x[[f'obs_F41_cat{k}' for k in (7,8,9)]].sum(axis=1)).sum(),(x[t+'_share_high']>x[[f'obs_F41_cat{k}' for k in (7,8,9)]].sum(axis=1)).sum()))
    oc=[100*x[f'obs_F41_cat{k}'].mean() for k in range(10)]; ac=[100*x[f'{t}_F41_cat{k}'].mean() for k in range(10)]
    print('   F41 category mean shares: respondents %.2f-%.2f; after imputation %.2f-%.2f'%(min(oc),max(oc),min(ac),max(ac)))
    # MAR benchmark
    m=pd.read_csv(ESS/'additional_checks/two_item_MAR.csv').set_index('country')
    d1=100*g18.estimate-m.G18_MAR_pct; d2=100*gap.estimate-m.gap_MAR_pp
    print('MAR: G18 MAR mean %.2f main %.2f; main higher in %d; mean diff %+.2f | gap MAR mean %.2f; main smaller in %d; mean diff %+.2f; MAR gap positive %d same set %s'%(m.G18_MAR_pct.mean(),100*g18.estimate.mean(),(d1>0).sum(),d1.mean(),m.gap_MAR_pp.mean(),(d2<0).sum(),d2.mean(),(m.gap_MAR_pp>0).sum(),set(m.index[m.gap_MAR_pp>0])==set(gap.index[gap.estimate>0])))
C=T[(0,'cal')]; C.to_csv(OUT/'calibrated_by_country.csv',index=False)
