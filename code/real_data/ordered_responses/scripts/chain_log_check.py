"""Count safeguards in the supplied R2 program using only the masking experiment's logs."""
import csv
import json
from pathlib import Path
import re

LOG=Path("logs")
records=[]
for path in sorted(LOG.glob("*_*.log")):
    text=path.read_text()
    if "smoke test" in text:
        continue
    m=re.search(r"(\w{2}) (respondent|standard) fold=(\d+) rep=(\d+) seed=(\d+) K=(\d+),(\d+) n=(\d+) masked=(\d+)",text)
    if m is None or not text.endswith("s finished\n"):
        continue
    country,mode,f,rep,seed,k1,k2,n,masked=m.groups()
    src=Path("out")/(f"{mode}_{country}_f{int(f):02d}_r{rep}.json")
    if not src.is_file():
        continue
    job=json.loads(src.read_text())
    assert job["country"]==country and job["fit_seed"]==int(seed) and job["n"]==int(n)
    assert sum(d['n'] for d in job["items"].values())==int(masked)
    sections=text.split("continuous cols:range")
    assert len(sections)==2
    events=re.findall(r"omega min: ([^\n]+)\n\((\d+),\)",sections[1])
    assert len(events)==sections[1].count('omega min:')
    assert all(float(z)==0. and int(dim) in (int(n)*10,int(n)*20) for z,dim in events)
    records.append(dict(country=country,mode=mode,fold=f,rep=rep,slurm_id=path.stem,
        # Fitting stdout was muted. Only the fixed-parameter phase emits PG logs.
        pg_sampling_calls_with_clip=len(events),
        pg_sampling_shape1=sum(int(dim)==int(n)*20 for _,dim in events),
        pg_sampling_shape2=sum(int(dim)==int(n)*10 for _,dim in events),
        eta_cleanup=job["kernels"]["eta"]["nonfinite_before_original_cleanup"],
        xi_cleanup=job["kernels"]["xi"]["nonfinite_before_original_cleanup"]))
if not records:
    raise SystemExit("No completed full fits in logs yet.")
assert len(set((z["country"],z["mode"],z["fold"],z["rep"]) for z in records))==len(records)
with open("safeguards.csv","w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=records[0].keys())
    w.writeheader()
    w.writerows(records)
print("completed logs",len(records))
print({k:sum(r[k] for r in records) for k in list(records[0])[5:]})
