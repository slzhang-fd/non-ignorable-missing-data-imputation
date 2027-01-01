"""Independent checks of masks and true held-out totals, plus two training-only baselines.

Uses survey weights among the masked answers within each country.
Only aggregate outputs are written. Shares are stored as fractions until reporting.
"""
from hashlib import sha256
from math import sqrt
from statistics import NormalDist

import numpy as np
import pandas as pd

from design import DATA, ROOT, HERE, COLS, ITEMS, SEED, check_files

AUD=HERE.parent/"checks"
TABLE=ROOT/"output/ess/tables/nonresponse_decomposition_wide.csv"
REF_PAIR=ROOT/"output/ess/figures/self_interest_gap_forest_cc_vs_mnar_low02_high_07.csv"


def weighted(a,b):
    return np.dot(a,b)/b.sum()


def run():
    check_files()
    data=pd.read_csv(DATA/"response_xcov_data.csv")
    weights=pd.read_csv(DATA/"post_weights.csv")
    assert (weights.cntry==data.cntry).all()
    data["w"]=weights.pspweights
    orig=pd.read_csv(TABLE).set_index("country")
    cc_pair=pd.read_csv(REF_PAIR).set_index("country")
    masks=pd.read_csv(AUD/"masks.csv").set_index(["country","fold"])
    truth=[]
    pairs=[]
    for idx,c in enumerate(sorted(orig.index)):
        sub=data.loc[data.cntry==idx].reset_index(drop=True)
        assert masks.loc[(c,1),"idx"]==idx and len(sub)==masks.loc[(c,1),"n"]
        w=sub.w.to_numpy()
        tests=np.zeros((10,len(w),20),dtype=bool)
        for item,name in ITEMS.items():
            j=COLS[item]
            use=sub[name].notna()
            if name+"NA" in sub:
                use &= sub[name+"NA"].eq(0)
            ids=sub.index[use].to_numpy().copy()
            np.random.Generator(np.random.PCG64([SEED,idx,j])).shuffle(ids)
            # Round each boundary to the nearest integer, with half ties rounded up.
            edges=[int(len(ids)*f/10+.5) for f in range(1,10)]
            y=sub[name].to_numpy()*10
            if item in ["G18","G19"]:
                event=y[ids]>=5 if item=="G18" else y[ids]<=3
                assert abs(weighted(event,w[ids])-orig.loc[c,"mu_obs_"+name])<1e-9
            for f,hold in enumerate(np.split(ids,edges)):
                tests[f,hold,j]=True
                assert len(hold)==masks.loc[(c,f+1),item]
                train=np.setdiff1d(ids,hold)
                assert not np.intersect1d(train,hold).size
                a,b=(2.5,6.5) if item=="F41" else (3.5,4.5)
                yh=y[hold]
                wh=w[hold]
                yt=y[train]
                wt=w[train]
                mu=weighted(yt,wt)
                norm=NormalDist(mu,sqrt(weighted((yt-mu)**2,wt)))
                trues={"mean":yh,"low":yh<a,"middle":(yh>a)&(yh<b),"high":yh>b}
                trainvals={"mean":yt,"low":yt<a,"middle":(yt>a)&(yt<b),"high":yt>b}
                normal={"mean":mu,"low":norm.cdf(a),"middle":norm.cdf(b)-norm.cdf(a),
                        "high":1.-norm.cdf(b)}
                for label in trues:
                    truth.append(dict(country=c,fold=f+1,item=item,metric=label,
                          n=len(hold),n_train=len(train),sw=wh.sum(),sw2=wh@wh,
                          obs=weighted(trues[label],wh),obs_uw=np.mean(trues[label]),
                          empirical=weighted(trainvals[label],wt),normal=normal[label]))
            assert np.array_equal(tests[:,:,j].sum(0),use.astype(int))
        both=sub.topinfr.notna().to_numpy() & sub.hinctnta.notna().to_numpy()
        xall=sub.hinctnta.to_numpy()*10
        yall=sub.topinfr.to_numpy()*10
        l=both&(xall<=2)
        h=both&(xall>=7)
        gap=weighted(yall[l]>=5,w[l])-weighted(yall[h]>=5,w[h])
        assert abs(gap-cc_pair.loc[c,"cc_estimate"])<1e-9
        for f in range(10):
            m=tests[f]
            assert sha256(m.tobytes(order="C")).hexdigest()==masks.loc[(c,f+1),"mask_sha256"]
            for anchor in ("G18","F41"):
                inc=both&m[:,COLS[anchor]]
                x=xall[inc]; y=yall[inc]; wt=w[inc]
                triples=dict(x=x,y=y,xx=x**2,yy=y**2,xy=x*y,lower=x<=2,upper=x>=7,
                             joint_lower=(x<=2)&(y>=5),joint_upper=(x>=7)&(y>=5))
                pairs.append(dict(country=c,fold=f+1,anchor=anchor,n=int(inc.sum()),
                             sw=wt.sum(),n_both=int((both&m[:,0]&m[:,7]).sum()),
                             **{a:weighted(b,wt) for a,b in triples.items()}))
    r=pd.DataFrame(truth)
    r.to_csv(AUD/"reference.csv",index=False,float_format="%.15g")
    pd.DataFrame(pairs).to_csv(AUD/"pairs_reference.csv",index=False,float_format="%.15g")
    print("All masks, eligible counts, original G18/G19 proportions and original F41/G18 complete-case gaps checked.")
    print("First-fold held-out counts and diagnostic baselines, equal country weights.")
    g=r[(r.fold==1)&r.item.isin(["G18","G19","F41"])].copy()
    for col in ["obs","empirical","normal"]:
        g.loc[g.metric!="mean",col]*=100
    print(g.groupby(["item","metric"]).agg(n=("n","sum"),truth=("obs","mean"),
          training=("empirical","mean"),fitted_normal=("normal","mean")).round(4).to_string())


if __name__=="__main__":
    run()
