# Estimates and standard errors from the fits with kappa held fixed (Supplement D.10, Table S12).
# Reads the fits in res_MODE/ written by fit_fixed_kappa.py (MODE: zero, double, times5) and computes the same
# quantities as calibrated_cutpoints/calibrated_estimates.py does for the main fits, with its functions:
# calibrated cutpoints, Robins-Wang standard errors that include the estimation of the cutpoints, and the
# results with the fixed cutoffs of Supplement D.9. No model is fitted and no imputation is drawn.
#     export REPRO=/path/to/reproducibility_materials
#     python refit_estimates.py ../../../output/ess/sensitivity_kappa zero double times5
# Writes MODE_long.csv (one row per fit, cutpoint rule and quantity) and MODE_extra.csv (cutpoints per fit).
# NPROC sets the number of processes.
import sys, os
from collections import OrderedDict
from pathlib import Path
import numpy as np, pandas as pd, torch
from multiprocessing import Pool
HERE = Path(__file__).resolve().parent
os.environ.setdefault("REPRO", str(HERE.parents[2]))
os.environ.setdefault("RAW", "")                       # the ESS file of edition 3.1 is not read here
sys.path.insert(0, str(HERE.parent / "calibrated_cutpoints"))
from calibrated_estimates import COLS3, CUTS, KEYS, Reader, cut_influence, jacobian, norm, npar, quantities
from design import load, setup
from calibrate import fit_cutoffs
FRAME = WEIGHTS = None

def one(task):
    mode, i, rep = task
    c, k1, k2, y, x, w0, folds = setup(FRAME, WEIGHTS, i)
    valid = folds >= 0; n = len(w0); w = w0 / w0.sum()
    with (HERE / f"res_{mode}" / f"{c}_K{k1}_{k2}_rep{rep}.pkl").open("rb") as s: obj = Reader(s).load()
    comp, sc, observed, D, lam = obj[:5]; flat = obj[9].double()
    np.testing.assert_allclose(obj[10].numpy(), y, rtol=0, atol=1e-10, equal_nan=True)
    full = torch.stack(comp).numpy(); M = len(full); S = observed.numpy(); Dn = D.numpy(); p_ = S.shape[1]
    diffs = [(t - observed).numpy() for t in sc]
    params = npar(flat, k1, k2)
    try:
        tol = 1.e-7; cal = fit_cutoffs(y, x, w0, valid, params, COLS3)
    except AssertionError:          # quadrature check of calibrate.py, repeated with tolerance 1e-5
        tol = 1.e-5; cal = fit_cutoffs(y, x, w0, valid, params, COLS3, tol)
    ccal = {k: cal[it]["cuts"][j] for k, (it, j) in CUTS.items()}
    cfix = dict(t18=.45, t19=.35, tlo=.25, thi=.65)
    rows = []; extra = OrderedDict(mode=mode, country=c, rep=rep, n=n, p=p_, K1=k1, **{k: float(10 * v) for k, v in ccal.items()})
    extra["kappa_norm"] = float(np.linalg.norm(params["W_kappa"])); extra["quadrature_tolerance"] = tol
    for tag, cuts in (("fix", cfix), ("cal", ccal)):
        est, u, a = quantities(full, y, w, cuts)
        G = np.zeros((len(est), p_)); Gw = np.zeros_like(G)
        for t, df_ in zip(u, diffs):
            G += t.T @ df_ / (M * n); Gw += (t * w[:, None]).T @ df_ / M
        base = w[:, None] * u.mean(0)
        if tag == "cal":
            psi, B = cut_influence(y, x, w0, valid, flat, k1, k2, cal)
            J = jacobian(full, w, cuts, a)
            base = base + psi @ J.T; G = G + J @ B; Gw = Gw + J @ B
            extra.update({f"se_{k}": float(10 * norm(psi[:, q] + Dn @ B[q] / n)) for q, k in enumerate(CUTS)})
        se = dict(rw=norm(base + Dn @ G.T / n), wd=norm(base + Dn @ Gw.T / n), direct=norm(base))
        for j, name in enumerate(KEYS):
            row = OrderedDict(mode=mode, country=c, rep=rep, tag=tag, quantity=name, estimate=est[j])
            row.update({"se_" + k: v[j] for k, v in se.items()}); rows.append(row)
    return rows, extra

def init():
    global FRAME, WEIGHTS
    FRAME, WEIGHTS = load()

if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    init()
    for mode in sys.argv[2:]:
        tasks = [(mode, i, r) for i in range(29) for r in range(5)]
        rows = []; extras = []
        with Pool(min(int(os.environ.get("NPROC", "100")), len(tasks)), initializer=init) as p:
            for k, (rs, ex) in enumerate(p.imap_unordered(one, tasks)):
                rows += rs; extras.append(ex); print(mode, ex["country"], ex["rep"], "done", k + 1, flush=True)
        pd.DataFrame(rows).sort_values(["country", "rep", "tag", "quantity"]).to_csv(out / f"{mode}_long.csv", index=False, float_format="%.12g")
        pd.DataFrame(extras).sort_values(["country", "rep"]).to_csv(out / f"{mode}_extra.csv", index=False, float_format="%.12g")
