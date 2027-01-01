"""Pack this experiment's aggregate cutoff diagnostics only."""
import json,gzip,re,hashlib
from pathlib import Path
from collections import Counter
rows=[]
counts=Counter()
for f in sorted(Path("cut_out").glob("*.json")):
    assert not f.is_symlink() and f.stat().st_size<10000
    assert re.fullmatch(r"(?:application_[A-Z]{2}|test_respondent_[A-Z]{2}_f[0-9]{2}_r0)\.json",f.name)
    obj=json.loads(f.read_text())
    if "fold" in obj:
        assert set(obj)=={"country","mode","fold","rep","items","pairs","mask_sha256","max_cdf_error"}
        assert all(len(v["truth"])==4 for v in obj["pairs"].values())
        assert all(set(v)=={"sw","n","obs","imp","obs_uw","imp_uw"} for v in obj["items"].values())
    else:
        assert set(obj)=={"country","fits","copies","S5_fit_min","S5_fit_max","gap_R2","gap_5","items"}
        assert all(set(v)=={"obs","missing","all","S","D"} for v in obj["items"].values())
    assert len(obj["items"])<=12
    counts[obj.get("fold",0)]+=1
    rows.append(json.dumps(obj,sort_keys=True,allow_nan=False,separators=(",",":"))+"\n")
print(dict(counts))
if rows:
    payload=gzip.compress("".join(rows).encode(),mtime=0)
    path=Path("cutoffs.jsonl.gz")
    path.write_bytes(payload)
    print(hashlib.sha256(payload).hexdigest(),path)
