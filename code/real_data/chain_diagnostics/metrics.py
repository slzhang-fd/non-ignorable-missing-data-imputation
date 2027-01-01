# Table S9 (Supplement D.8): lag-one autocorrelation, effective sample size and Monte Carlo standard deviation
# from the two additional chains of Iceland and Italy. Runs on a laptop.
#     python metrics.py
# Input : output/ess/chain_diagnostics/{IS,IT}_chain{1,2}.csv (chain_check.py).
# Output: output/ess/chain_diagnostics/metrics.csv.
from pathlib import Path
import numpy as np, pandas as pd
D=Path(__file__).resolve().parents[3]/"output/ess/chain_diagnostics"
def obm(x,b):
    m,n=x.shape
    run=np.lib.stride_tricks.sliding_window_view(x, b, axis=1).mean(2)
    a,b1=run.shape
    assert a==m and b1==n-b+1
    within=np.mean(x.var(1,ddof=1))
    long=(run-x.mean(1,keepdims=True))**2
    var=n*b/(n-b)*np.mean(long)
    return m*n*within/var,np.sqrt(var/(m*n)),np.sqrt(var/b)
def spec(x):
    m,n=x.shape
    u=x-x.mean(axis=1,keepdims=True)
    acov=lambda lag:(u[:,:n-lag]*u[:,lag:]).mean()
    ac=np.array([acov(i) for i in range(200)])
    pairs=(ac.reshape(-1,2).sum(1)/ac[0])
    cum=np.minimum.accumulate(pairs)
    tau=-1+2*cum[cum>0].sum()
    return ac[1]/ac[0],ac[5]/ac[0],n*m/tau
def stats():
    results=[]
    for c in ['IS','IT']:
        df=[pd.read_csv(D/f'{c}_chain{k}.csv') for k in [1,2]]
        for name in df[0].columns:
            x=np.stack([j[name].values for j in df])
            assert x.shape==(2,2000) and np.isfinite(x).all()
            m,n=x.shape
            sf=1 if name in ['corr','score'] else 100
            x=x*sf
            lag1,lag5,ess_geyer=spec(x)
            ess,mcse,_=obm(x,40)
            ess20,_,batch20=obm(x,20)
            ess80,_,_=obm(x,80)
            seg=x.reshape(4,1000)
            W=seg.var(1,ddof=1).mean()
            B=1000*seg.mean(1).var(ddof=1)
            rhat=np.sqrt((999*W+B)/(1000*W))
            results.append(dict(country=c,endpoint=name,scale=sf,mn=x.mean(),sd=x.std(ddof=1),lag1=lag1,lag5=lag5,ess=ess,mcse=mcse,sdavg20=batch20,ess20=ess20,ess80=ess80,ess_geyer=ess_geyer,rhat=rhat,ratio20=batch20/(np.mean(x.var(1,ddof=1))/20)**.5))
    return pd.DataFrame(results)
if __name__=='__main__':
    a=stats()
    a.to_csv(D/'metrics.csv',index=False)
    print(a.round(dict(mn=4,sd=4,lag1=3,lag5=3,ess=0,mcse=5,sdavg20=5,ess20=0,ess80=0,ess_geyer=0,rhat=5,ratio20=3)).to_string(index=False))

