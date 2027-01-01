"""Combine only aggregate outputs from the solution folder on the server."""
from pathlib import Path
import gzip,hashlib,json,re
from collections import Counter
from math import isfinite


def check(obj):
    if isinstance(obj,dict):
        assert len(obj)<=60 and not set(obj).intersection({"responses","predictions","params","raw_data","scores"})
        for v in obj.values(): check(v)
    elif isinstance(obj,list):
        assert len(obj)<=20
        for v in obj: check(v)
    elif isinstance(obj,(float,int)): assert isfinite(obj)
    else: assert isinstance(obj,str) and len(obj)<=64


acc=[]
counts=Counter()
files=sorted(f for f in Path("out").glob("*.json") if not f.name.startswith("archive_"))
files+=sorted(Path("country_summary").glob("archive_*.json"))
for f in files:
    assert f.is_file() and not f.is_symlink() and f.stat().st_size<50000
    assert re.fullmatch(r"(?:archive_[A-Z]{2}|(?:ordinal|calibrated)_[A-Z]{2}_f[0-9]{2}_r[0-4])\.json",f.name)
    o=json.loads(f.read_text())
    check(o)
    assert o["method"] in ("ordinal","calibrated","archive") and o["copies"]==20
    if o["method"]=="archive":
        assert set(o["raw"]["items"])==set(o["calibrated"]["items"])=={"G18","G19","F41"}
    else:
        assert "scored" in o and "items" in o["scored"]
    counts[(o["method"],o.get("fold"))]+=1
    acc.append(json.dumps(o,allow_nan=False,separators=(",",":"))+"\n")
print(dict(counts))
if acc:
    path=Path("solution.jsonl.gz")
    content=gzip.compress("".join(acc).encode(),mtime=0)
    path.write_bytes(content)
    print(hashlib.sha256(content).hexdigest(),path)
