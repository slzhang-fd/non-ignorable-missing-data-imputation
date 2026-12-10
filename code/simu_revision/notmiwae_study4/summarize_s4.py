"""Summarise the not-MIWAE runs on Study IV, next to the proposed method (Studies IV-1, IV-2).
usage: python summarize_s4.py [RES_DIR] [PROPOSED_RES_DIR]
  RES_DIR           folder with s4_{oracle,wrong,none}_{rep}.json            (default res)
  PROPOSED_RES_DIR  folder with simu4_{1,2}_res_{rep}.pkl from simu4_20/     (optional)
Writes summary_s4.csv (one row per method and item) and errors_s4.json (per-replicate errors).
Truth: exact population means (s4_data.true_means). Coverage is given in two ways:
  cover_own:    interval of each replicate uses that replicate's own standard error;
  cover_median: every replicate uses 1.96 x the median standard error over replicates
                (the convention of the existing summary scripts, e.g. simu4_2_summary.py)."""
import csv, glob, json, os, pickle, sys
import torch
from s4_data import true_means

res_dir = sys.argv[1] if len(sys.argv) > 1 else "res"
prop_dir = sys.argv[2] if len(sys.argv) > 2 else None
truth = true_means()
rows, errors = [], {}


def add(name, est, se, reps):
    est, err = torch.as_tensor(est).double(), None
    err = est - truth
    out = {"bias": err.mean(0), "median_error": err.median(0).values, "emp_sd": est.std(0),
           "rmse": err.pow(2).mean(0).sqrt()}
    if se is not None:
        se = torch.as_tensor(se).double()
        out["mean_se"] = se.mean(0)
        out["cover_own"] = (err.abs() <= 1.96 * se).double().mean(0)
        out["cover_median"] = (err.abs() <= 1.96 * se.median(0).values).double().mean(0)
    for j in range(truth.numel()):
        rows.append({"method": name, "item": j + 1, "n_rep": len(reps), "truth": float(truth[j]),
                     **{k: float(v[j]) for k, v in out.items()}})
    errors[name] = {"reps": list(reps), "error": err.tolist()}


for mask, label in [("oracle", "not-MIWAE, true form (y1)"), ("wrong", "not-MIWAE, wrong form (y2)"),
                    ("none", "MIWAE (ignorable)")]:
    files = glob.glob(os.path.join(res_dir, f"s4_{mask}_*.json"))
    if not files:
        continue
    rs = sorted((json.load(open(f)) for f in files), key=lambda r: r["rep"])
    reps = [r["rep"] for r in rs]
    add(label + " | MI, Rubin", [r["est_mi"] for r in rs], [r["se_mi"] for r in rs], reps)
    add(label + " | single, eq.(15) for driver", [r["est_draw_mean"] for r in rs], None, reps)
    add(label + " | single, decoder means eq.(17)", [r["est_decoder_mean"] for r in rs], None, reps)
    if mask == "oracle":
        add("complete data (no missingness)", [r["complete_data_mean"] for r in rs], None, reps)
    if rs[0].get("mask_b") is not None:
        b = torch.tensor([r["mask_b"] for r in rs])
        print(f"{label}: mean estimated slopes b_j:", [round(v, 3) for v in b.mean(0).tolist()])
    bad = [r["rep"] for r in rs if r.get("data_check", "").startswith("DIFFERENT")]
    print(f"{label}: {len(rs)} replicates; data check: {sorted(set(r.get('data_check') for r in rs))}; differing: {bad}")

if prop_dir:
    for tag, label in [("simu4_1", "proposed, ignorable (IV-1)"), ("simu4_2", "proposed, non-ignorable (IV-2)")]:
        est, se, reps = [], [], []
        for rep in range(1, 101):
            f = os.path.join(prop_dir, f"{tag}_res_{rep}.pkl")
            if not os.path.exists(f):
                continue
            with open(f, "rb") as fh:
                obj = pickle.load(fh)
            est.append(obj[8].detach().double().flatten())
            se.append(obj[9].detach().double().flatten().sqrt())
            reps.append(rep)
        if est:
            add(label, torch.stack(est), torch.stack(se), reps)
            print(f"{label}: {len(reps)} replicates")

keys = ["method", "item", "n_rep", "truth", "bias", "median_error", "emp_sd", "rmse", "mean_se", "cover_own", "cover_median"]
with open("summary_s4.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    for r in rows:
        w.writerow({k: ("" if k not in r else (round(r[k], 5) if isinstance(r[k], float) else r[k])) for k in keys})
with open("errors_s4.json", "w") as f:
    json.dump(errors, f)

print("\nItem 1 (the variable that drives missingness):")
print(f"{'method':52s} {'n':>4s} {'bias':>8s} {'median':>8s} {'sd':>7s} {'rmse':>7s} {'cov_own':>8s} {'cov_med':>8s}")
for r in rows:
    if r["item"] == 1:
        c1 = f"{r['cover_own']:.2f}" if "cover_own" in r else ""
        c2 = f"{r['cover_median']:.2f}" if "cover_median" in r else ""
        print(f"{r['method']:52s} {r['n_rep']:4d} {r['bias']:8.4f} {r['median_error']:8.4f} {r['emp_sd']:7.4f} {r['rmse']:7.4f} {c1:>8s} {c2:>8s}")
print("\nItems 2 to 10: largest absolute bias and lowest coverage (own SE):")
methods = []
for r in rows:
    if r["method"] not in methods:
        methods.append(r["method"])
for m in methods:
    rr = [r for r in rows if r["method"] == m and r["item"] > 1]
    worst = max(rr, key=lambda r: abs(r["bias"]))
    cov = min((r["cover_own"] for r in rr if "cover_own" in r), default=None)
    print(f"{m:52s} max|bias| {abs(worst['bias']):.4f} (item {worst['item']})" + ("" if cov is None else f"  min coverage {cov:.2f}"))
