"""Pack *only* the per-fit aggregate results from this independent experiment."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re

p=argparse.ArgumentParser()
p.add_argument("--out",default="out")
p.add_argument("--dest",default="fits.jsonl.gz")
a=p.parse_args()
source=Path(a.out)
target=Path(a.dest)
keys={'country','idx','fold','rep','mode','mask_seed','fit_seed','mask_sha256',
      'k1','k2','n','copies','adam','sa','chain','seconds','kernels','items','pairs'}
counts=Counter()
lines=[]
seen=set()
for f in sorted(source.glob("*.json")):
    assert not f.is_symlink() and re.fullmatch(r"(respondent|standard)_[A-Z]{2}_f(0[1-9]|10)_r[0-4]\.json",f.name)
    assert f.stat().st_size<30000
    obj=json.loads(f.read_text())
    assert set(obj)==keys and obj["mask_seed"]==20261229
    assert set(obj["items"])=={'G18','G19','F41','G14a','G17a','G20'}
    for group in ("items","pairs"):
        for row in obj[group].values():
            assert row["n"]>0 and "sw" in row and "obs" in row and "imp" in row
            for arr in ('obs','imp'):
                assert len(row[arr])<20 and all(type(v)==float for v in row[arr].values())
    key=(obj['mode'],obj['country'],obj['fold'],obj['rep'])
    assert key not in seen
    seen.add(key)
    counts[(obj['mode'],obj['fold'])]+=1
    lines.append(json.dumps(obj,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n')
if not lines:
    raise SystemExit("No finished fits yet")
tmp=target.with_suffix(".part")
tmp.write_bytes(gzip.compress("".join(lines).encode(),mtime=0))
tmp.replace(target)
print(len(lines),dict(counts))
print(hashlib.sha256(target.read_bytes()).hexdigest(),target)
