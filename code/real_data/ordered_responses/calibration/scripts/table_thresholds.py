"""Visual audit of country-specific boundaries. Values are on the original score scales."""
from solution_stats import WD,CHECK,RESULTS,read
import numpy as np,pandas as pd
z=pd.read_csv(CHECK/"calibration_bounds.csv.gz")
assert len(z)==29*5*49 and not z.duplicated(["country","item","upper_category","fit"]).any()
assert z.max_cdf_error.max()<1.e-7
z["cutpoint"]=z.cutpoint.apply(lambda k:float({"minus_inf":"-inf","plus_inf":"inf"}.get(k,k)))
assert not z.cutpoint.isna().any()
assert z.groupby(["country","fit","item"]).cutpoint.apply(lambda x:x.is_monotonic_increasing).all()
ref=pd.read_csv(WD.parent/"checks/masks.csv").groupby("country").sum(numeric_only=True)
for item,a in z.groupby("item"):
    assert np.array_equal(a.country.map(ref[item]).to_numpy(),a.n_respondents.to_numpy())
keys={"G18_high":("G18",5),"G18_fair_lower":("G18",4),"G19_low":("G19",4),
      "F41_low":("F41",3),"F41_high":("F41",7)}
table=[]
for c,d in z.groupby("country"):
    row=dict(country=c)
    for label,(item,k) in keys.items():
        vals=d[(d.item==item)&(d.upper_category==k)].sort_values("fit").cutpoint
        assert len(vals)==5 and np.all(np.isfinite(vals))
        for key,v in (("median",vals.median()),("min",vals.min()),("max",vals.max())):
            row[label+"_"+key]=v
    table.append(row)
out=pd.DataFrame(table)
validation=[x for x in read() if x["method"]=="calibrated" and x["fold"]==1]
assert len(validation)==29
for label,(item,k) in keys.items():
    out[label+"_train90"]=out.country.map({u['country']:u['cuts'][item]['cutoffs'][k-1] for u in validation})
out.to_csv(RESULTS/"thresholds.csv",index=False,float_format="%.8f")
z[["country","fit","item","upper_category","cutpoint","n_respondents","max_cdf_error"]].to_csv(
    RESULTS/"thresholds_by_fit.csv",index=False,float_format="%.12g")
short=out[["country"]+[k+"_median" for k in keys]].copy()
short.columns=["国家","G18 过高界线","G18 公平下界","G19 过低界线","F41 低收入组上界","F41 高收入组下界"]
short.to_csv(RESULTS/"thresholds_readable.csv",index=False,float_format="%.4f",encoding="utf-8-sig")
print(out.filter(regex="_median").agg(["min","median","max"]).round(4).to_string())
print("Largest across-fit variation in G18 boundary",float((out.G18_high_max-out.G18_high_min).max()))
print(out.sort_values('G18_high_median').iloc[[0,1,14,-2,-1]][["country","G18_high_median","G18_high_min","G18_high_max","G18_high_train90"]].round(4))
print("Nonfinite endpoint thresholds",int(np.isinf(z.cutpoint).sum()),"quad check",z.max_cdf_error.max())
print("Max within-country change from replacing half-step with calibrated classification is summarized separately.")
