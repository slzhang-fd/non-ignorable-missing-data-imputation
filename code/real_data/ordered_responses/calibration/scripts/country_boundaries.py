"""R2 per-country calibration boundaries only. Read archived fits on the original host.
The output contains survey response-scale cutoffs and summary differences, no respondent data.
"""
import sys
from pathlib import Path
import json
import numpy as np
import torch
from archive_totals import Reader,unpack_params
from design import check_files,load,setup,CODE,COLS
from calibrate import fit_cutoffs,apply_cutoffs,export_boundaries
from run_solution import full_score


def country(i):
    check_files()
    c,k1,k2,y,x,w,F=setup(*load(),i)
    raw=[]
    adj=[]
    out=[]
    limits=[]
    for rep in range(5):
        src=CODE/"real_data/admissible_aic/res"/f"{c}_K{k1}_{k2}_rep{rep}.pkl"
        with src.open("rb") as fp: o=Reader(fp).load()
        assert len(o)==11 and len(o[0])==20
        torch.testing.assert_close(o[10],torch.tensor(y),equal_nan=True)
        pred=torch.stack(o[0]).numpy()
        assert np.isfinite(pred).all() and (pred[:,np.isfinite(y)]==y[np.isfinite(y)]).all()
        pm=unpack_params(o[9],k1,k2)
        params={key:t.numpy() for key,t in pm.items() if isinstance(t,torch.Tensor)}
        cut=fit_cutoffs(y,x,w,F>=0,params,COLS)
        decoded=apply_cutoffs(pred,np.isnan(y),cut,COLS)
        v=full_score(y,decoded,w,F>=0)
        full=v["items"]["G18"]
        adj.append(full["missing"]["high"]-full["observed"]["high"])
        d=export_boundaries(cut)
        for item,row in d.items():
            for level,t in enumerate(row["cutoffs"]):
                out.append(dict(country=c,fit=rep+1,item=item,upper_category=level+1,
                                cutpoint=t,n_respondents=row["n_train"]))
        limits.append(max(row["max_cdf_error"] for row in d.values()))
        del o,pm,params,pred,decoded
    old=json.loads((Path("country_summary")/f"archive_{c}.json").read_text())["calibrated"]["items"]["G18"]
    assert abs(np.mean(adj)-old["missing"]["high"]+old["observed"]["high"])<1e-10
    p=Path("boundaries")/f"thresholds_{c}.json"
    assert not p.exists()
    p.write_text(json.dumps(dict(country=c,rows=out,S_min_pp=100*min(adj),S_max_pp=100*max(adj),
                  max_cdf_error=max(limits)),allow_nan=False)+"\n")
    print(c,"cut points verified")


def pack():
    import csv,gzip,hashlib
    files=sorted(Path("boundaries").glob("thresholds_??.json"))
    assert len(files)==29
    data=[json.loads(p.read_text()) for p in files]
    assert len(set(v['country'] for v in data))==29
    rows=[]
    for z in data:
        assert len(z["rows"])==245
        for r in z["rows"]:
            assert set(r)=={"country","fit","item","upper_category","cutpoint","n_respondents"}
            assert r['country']==z['country'] and r["n_respondents"]>50
            r.update(S_min_pp=z["S_min_pp"],S_max_pp=z["S_max_pp"],max_cdf_error=z["max_cdf_error"])
            rows.append(r)
    path=Path("calibration_bounds.csv.gz")
    with gzip.open(path,"wt",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(len(rows),hashlib.sha256(path.read_bytes()).hexdigest(),path)


if __name__=="__main__":
    if sys.argv[1]=="pack":
        pack()
    else:
        i=int(sys.argv[1])
        assert 0<=i<29
        country(i)
