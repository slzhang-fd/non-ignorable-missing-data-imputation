# AIC of every country and model specification of the dimension search (Supplement D.3). The first 464 rows
# are the 29 countries crossed with the 16 specifications of Table S5; the last 145 rows are the same countries
# crossed with the five further specifications. Runs on a laptop.
#     python export_grid.py --root $REPRO --out $REPRO/output/ess/companion_files
# Output: AIC_grid_S5.csv (the file cited in D.3).
import argparse,pickle
from pathlib import Path
import numpy as np,pandas as pd
class ReadNumpy(pickle.Unpickler):
    def find_class(self,m,k):
        if m in ('numpy','numpy._core.multiarray','numpy.core.multiarray','numpy._core.numeric') and k in ('_reconstruct','dtype','ndarray','_frombuffer'):
            return super().find_class(m,k)
        raise ValueError((m,k))
ap=argparse.ArgumentParser()
ap.add_argument('--root',type=Path,required=True)
ap.add_argument('--out',type=Path,required=True)
args=ap.parse_args()
with (args.root/'code/real_data/per_country_selection/results_extension/summary_extension.pkl').open('rb') as f:
    a=ReadNumpy(f).load()
counts=pd.read_csv(args.root/'output/ess/sensitivity_K1/r24_fit_diagnostics.csv')
sel=counts.loc[counts.offset.eq(0),['country','N','K1','K2']].drop_duplicates().set_index('country')
assert len(sel)==len(a['countries'])==29
grid=list(zip(map(int,a['n_eta_all']),map(int,a['n_xi_all'])))
assert grid[16:]==[(9,2),(10,1),(10,2),(11,1),(11,2)]
rows=[]
for jset in (range(16),range(16,21)):
    for i,c in enumerate(a['countries']):
        n=int(sel.loc[c,'N'])
        for j in jset:
            x,y=grid[j]
            nu=80+30*x+30*y+x*y-x*(x-1)//2-y*(y-1)//2
            fit=int(n>=5*nu)
            chosen=int((x,y)==(int(sel.loc[c,'K1']),int(sel.loc[c,'K2'])))
            v=a['aic'][i,j]
            assert fit==int(np.isfinite(v))
            if fit: assert abs(v-2*(nu-a['ll_is'][i,j]))<1.e-7
            rows.append([c,n,x,y,nu,n/nu,int(n>=10*nu),chosen,fit,v])
r=pd.DataFrame(rows,columns="country N K1 K2 npar N_per_param ten_to_one selected fitted AIC".split())
assert len(r)==609 and not r.duplicated(['country','K1','K2']).any()
assert r.iloc[:464].fitted.sum()==327 and r.iloc[464:].fitted.sum()==38
assert r.iloc[464:].ten_to_one.sum()==0
assert r.groupby('country').selected.sum().eq(1).all()
for c,q in r.groupby('country'):
    sub=q[q.ten_to_one==1]
    expect=q[(q.K1==1)&(q.K2==1)].index[0] if sub.empty else sub.AIC.idxmin()
    assert q.selected.idxmax()==expect
assert sum(r.groupby('country').AIC.idxmin()>=464)==9
args.out.mkdir(exist_ok=True,parents=True)
r.to_csv(args.out/'AIC_grid_S5.csv',index=False,float_format='%.10g')
