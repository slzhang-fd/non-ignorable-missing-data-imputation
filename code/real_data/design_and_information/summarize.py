# Combines the output of postprocess.py over the five fits of each country (Supplement D.6 and D.8) and checks
# it against the estimates and standard errors of the main analysis. Runs on a laptop.
#     python summarize.py --root $REPRO --work $REPRO/output/ess/design_and_information --out $REPRO/output/ess/design_and_information
# Output: ESS_information.csv (the file cited in D.8) and ESS_sensitivity_fixed_cutoffs.csv.
from pathlib import Path
from statistics import NormalDist
import argparse
import pandas as pd,numpy as np
ap=argparse.ArgumentParser()
ap.add_argument('--root',type=Path,required=True,help='Path to reproduction archive')
ap.add_argument('--work',type=Path,default=Path(__file__).resolve().parent)
ap.add_argument('--out',type=Path,required=True)
args=ap.parse_args()
K=args.work
V=args.root/'output/ess'
out=args.out
out.mkdir(parents=True,exist_ok=True)
def read(tag):
    return pd.concat([pd.read_csv(p) for p in sorted(K.glob(f'{tag}_[0-9]*.csv'))],ignore_index=True)
def close(a,b,atol=1.e-10):
    np.testing.assert_allclose(a,b,atol=atol,rtol=1.e-8)
p=read("post").sort_values(['country','rep','outcome'])
i=read("info").sort_values(['country','rep'])
z95=NormalDist().inv_cdf(.975);zbon=NormalDist().inv_cdf(1-.025/29)
KEYS=['G18','G19','G26','G27','gap','corr','G18_D','G18_mean_S','G18_S']
CODES=['top_income_unfair_G18','bottom_income_unfair_G19','equality_G26','equity_G27','self_interest_gap','corr_income_topinfr']
assert len(i)==145 and len(p)==145*9 and len(i.country.unique())==29
assert not p.duplicated(['country','rep','outcome']).any() and not i.duplicated(['country','rep']).any()
assert set(p.rep)==set(range(5)) and p.groupby(['country','rep']).outcome.nunique().eq(9).all()
print('rank check',i.query('rank_S!=p or rank_D!=p').country.to_list(), 'indefinite fits',sum(i.negative>0), 'n missing',i.cond_info.isna().sum())
print('matrix maxima',i[['err_A','err_I','relative_cond_diff','diag_error']].max().to_dict())
print('countries indefinite five times:',','.join(i.groupby('country').negative.min().loc[lambda x:x>0].index))
s=p.groupby(['outcome','country']).agg({k:('mean' if k in ['estimate','exclude_DK'] else 'median') for k in p.columns[3:]}).reset_index()
s['ratio']=s.se_design/s.se_original
s['W_ratio']=s.se_weighted/s.se_original
s['DK_change']=s.exclude_DK-s.estimate

ref=pd.read_csv(V/'sensitivity_K1/r24_estimates_long.csv').query('offset==0')
ref['outcome']=ref.estimand.map(dict(zip(CODES,KEYS[:6])))
j=p.merge(ref,on=['country','rep','outcome'],suffixes=['','_published'],validate='one_to_one')
assert len(j)==870
close(j.estimate,j.estimate_published)
close(j.se_original,j.se)
assert i.notna().all().all()
assert i.rank_S.eq(i.p).all() and i.rank_D.eq(i.p).all()
assert i.relative_cond_diff.max()<1.e-7 and i.err_A.max()<1.e-8 and i.err_I.max()<1.e-8
assert i.diag_error.max()<1.e-8 and i.negative.eq(i.negative_inverse).all()
assert (i.nSingle.gt(0)==i.country.eq('HU')).all()
assert (i.groupby('country').rep.nunique()==5).all()
print('condition range',i.cond_info.min(),i.cond_info.max(),'largest non-IT',i.loc[i.country.ne('IT'),'cond_info'].max())
assert i.nlargest(5,'cond_info').country.eq('IT').all()
assert s[s.outcome.isin(KEYS[:6])].notna().all().all()
other=p.loc[p.country.ne("HU")]
print('excluding HU max singleton convention difference',abs(other.se_design-other.se_drop_singleton).max())
np.testing.assert_allclose(other.se_design,other.se_drop_singleton,atol=1.e-14,rtol=1.e-13)
close(p.loc[p.country.eq('HU'),'se_design']/p.loc[p.country.eq('HU'),'se_drop_singleton'],np.sqrt(132/131))
decomp=pd.read_csv(V/'script_outputs/nonresponse_decomp_results/nonresponse_decomposition_by_fit_rep.csv').query('variable=="topinfr"')
for code,key in [('G18_D','cc_distortion'),('G18_S','selection_contrast')]:
    x=p[p.outcome==code].merge(decomp,left_on=['country','rep'],right_on=['country','fit_rep'],validate='one_to_one')
    assert len(x)==145
    close(x.estimate,x[key])
    close(x.se_original,x['se_'+key])
assert sum(i.n)/5==48577 and sum(i.raw_n)/5==49519
for name in KEYS:
    a=s[s.outcome==name].set_index('country')
    unit=1 if name in ['corr','G18_mean_S'] else 100
    print(name,'median ratios weighted,design; range design; original and design median SE',np.round([a.W_ratio.median(),a.ratio.median(),a.ratio.min(),a.ratio.max(),unit*a.se_original.median(),unit*a.se_design.median()],5))
    if name in KEYS[:6]:
        diff=a.DK_change.abs()
        print('  means, abs diff mean/median/max, max country, sign switches',np.round([a.estimate.mean()*unit,a.exclude_DK.mean()*unit,diff.mean()*unit,diff.median()*unit,diff.max()*unit],6),diff.idxmax(),a.index[(a.estimate*a.exclude_DK)<0].tolist())
    if name in ['gap','corr']:
        print('  positive countries',a.loc[a.estimate>0].shape[0],a.loc[a.exclude_DK>0].shape[0])
        for z in [z95,zbon]:
            old=a.estimate.abs()>z*a.se_original
            new=a.estimate.abs()>z*a.se_design
            print('  critical value',z,'counts, before and after',old.sum(),new.sum(),'countries changed',a.index[old!=new].tolist())
            assert all((a.estimate.abs()>z*a.se_drop_singleton)==new)
        print(a.loc[['BE','FR','IE','HU','IT'],['estimate','se_original','se_design','exclude_DK']].to_string())
print('pointwise exclusion count for Table 2 rows')
top=s[s.outcome=='G18_D'].nlargest(8,'estimate').country.tolist()
for n in ['G18_D','G18_mean_S']:
    q=s[(s.outcome==n)&s.country.isin(top)]
    print(n,(q.estimate.abs()>z95*q.se_original).sum(),(q.estimate.abs()>z95*q.se_design).sum())
# One record per country and estimand. After exclusion the target population
# changes, so only the six original scientific estimands have new point values.
table=s[['country','outcome','estimate','se_original','se_weighted','se_design','exclude_DK']].copy()
table.insert(2,'unit',np.select([s.outcome.eq('corr'),s.outcome.eq('G18_mean_S'),s.outcome.isin(['gap','G18_D','G18_S'])],
                        ['correlation','score_points','percentage_points'],'percent'))
table['outcome']=pd.Categorical(table.outcome,KEYS,ordered=True)
table=table.sort_values(['country','outcome'])
cols=['estimate','se_original','se_weighted','se_design','exclude_DK']
table[cols]=table[cols].multiply(np.where(table.unit.str.startswith("percent"),100.,1.),axis=0)
table=table.rename(columns={'se_weighted':'se_weighted_derivative','exclude_DK':'estimate_excluding_DK'})
table.to_csv(out/'ESS_sensitivity_fixed_cutoffs.csv',index=False,float_format='%.10g')
info=i.assign(fit=i.rep+1).rename(columns={'cond_info':'condition_2','negative':'negative_eigenvalues'})
info=info[['country','fit','n','p','condition_2','negative_eigenvalues']]
info.to_csv(out/'ESS_information.csv',index=False,float_format='%.10g')
print('verified: 870 original estimates and SEs, 290 G18 contrasts with SEs, 145 matrix identities')
