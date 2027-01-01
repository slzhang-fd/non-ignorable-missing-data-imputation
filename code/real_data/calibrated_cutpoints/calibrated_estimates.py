# ESS estimates with calibrated cutpoints for G18, G19 and the F41 income groups, with standard errors that
# include the estimation of the cutpoints (Table 2 Panel B, Figures 5, 6, S20, S21, S23; Supplement D.2, D.5 to D.9).
# Reads the saved fits in admissible_aic/res (selected models and the fits with one or two more factors) and the
# public ESS round 9 file, edition 3.1 (strata, sampling units and reasons for missing answers). No model is
# fitted and no imputation is drawn. Results with the fixed cutoffs of Supplement D.9 are written alongside.
#     export RAW=/path/to/ESS9e03_1.csv
#     python calibrated_estimates.py ../../../output/ess/calibrated_cutpoints            # all 435 fits
# Optional arguments: offsets (0,1,2), country indices, fit indices. NPROC sets the number of processes.
import sys, os, io, pickle
from collections import OrderedDict
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.special import ndtr
from multiprocessing import Pool
HERE = Path(__file__).resolve().parent
os.environ.setdefault("REPRO", str(HERE.parents[2]))
RAW = Path(os.environ["RAW"])
for d in ("ordered_responses/scripts", "ordered_responses/calibration/scripts", "design_and_information", "cv_5fold"):
    sys.path.insert(0, str(HERE.parent / d))
from design import CODE, ROOT, load, setup, dimensions
from calibrate import fit_cutoffs, mixture
import postprocess as pp
from _unpack import unpack_params
torch.set_num_threads(1); torch.set_default_dtype(torch.float64)
COLS3 = {"G18": 7, "G19": 8, "F41": 0}
CUTS = {"t18": ("G18", 4), "t19": ("G19", 3), "tlo": ("F41", 2), "thi": ("F41", 6)}
KEYS = ["G18", "G19", "G26", "G27", "gap", "corr", "G18_D", "G18_mean_S", "G18_S", "G19_D", "G19_S",
        "G26_D", "G26_S", "G27_D", "G27_S"]
BW = float(os.environ.get("BW", "0.025"))
FRAME = WEIGHTS = RAWDF = None

def npar(flat, k1, k2):
    return {k: v.numpy() for k, v in unpack_params(flat, k1, k2).items() if isinstance(v, torch.Tensor)}
def kern(z): return np.exp(-0.5 * (z / BW) ** 2) / (BW * np.sqrt(2 * np.pi))
norm = lambda h: np.linalg.norm(h, axis=0)

def quantities(full, y, w, cuts):
    """Estimates (fractions; correlation and score units) and complete-data influence functions (M,n,q).
    Recorded answers are used as recorded; cutpoints apply to imputed scores only."""
    r18 = np.isfinite(y[:, 7]); r19 = np.isfinite(y[:, 8]); rF = np.isfinite(y[:, 0])
    x, g = full[:, :, 0], full[:, :, 7]
    p = np.where(r18[None, :], g > .45, g > cuts["t18"]).astype(float)
    b = np.where(r19[None, :], full[:, :, 8] < .35, full[:, :, 8] <= cuts["t19"]).astype(float)
    lo = np.where(rF[None, :], x <= .25, x <= cuts["tlo"]).astype(float)
    hi = np.where(rF[None, :], x >= .65, x > cuts["thi"]).astype(float)
    margins = [p, b, (full[:, :, 16] < 1.5).astype(float), (full[:, :, 12] < 1.5).astype(float)]
    def avg(v, wt=w): return float(v.mean(0) @ wt)
    est = [avg(v) for v in margins]; u = [v - a for v, a in zip(margins, est)]
    def grp(ind, wt):
        q = avg(ind, wt); p1 = avg(ind * p, wt) / q
        return p1, q, ind * (p - p1) / q
    def joint(wt):
        zl, ql, ul = grp(lo, wt); zh, qh, uh = grp(hi, wt)
        dx = x - avg(x, wt); dy = g - avg(g, wt)
        tx = dx / np.sqrt(avg(dx ** 2, wt)); ty = dy / np.sqrt(avg(dy ** 2, wt)); rho = avg(tx * ty, wt)
        return [zl - zh, rho], [ul - uh, tx * ty - .5 * rho * (tx ** 2 + ty ** 2)], (zl, zh, ql, qh)
    ee, uu, aux = joint(w); est += ee; u += uu
    def contrasts(h, obs):
        o = obs.astype(float); pr = o @ w
        a = avg(h, w * o) / pr; bb = avg(h, w * (1 - o)) / (1 - pr); c = avg(h, w)
        ua = o * (h - a) / pr; ub = (1 - o) * (h - bb) / (1 - pr)
        return [c - a, bb - a], [h - c - ua, ub - ua]
    high, uh = contrasts(p, r18); mean, um = contrasts(10 * g, r18); low19, u19 = contrasts(b, r19)
    est += [high[0], mean[1], high[1], low19[0], low19[1]]; u += [uh[0], um[1], uh[1], u19[0], u19[1]]
    e26, u26 = contrasts(margins[2], np.isfinite(y[:, 16])); e27, u27 = contrasts(margins[3], np.isfinite(y[:, 12]))
    est += [e26[0], e26[1], e27[0], e27[1]]; u += [u26[0], u26[1], u27[0], u27[1]]
    return np.array(est), np.stack(u, axis=2), dict(p=p, b=b, lo=lo, hi=hi, pL=aux[0], pH=aux[1], piL=aux[2], piH=aux[3],
                                                     r18=r18, r19=r19, rF=rF, joint=joint, margins=margins, avg=avg)

def jacobian(full, w, cuts, a):
    """d estimate / d cutpoint for the quantities in KEYS, by kernel smoothing of the imputed scores."""
    k18 = kern(full[:, :, 7] - cuts["t18"]) * (~a["r18"])[None, :]
    k19 = kern(full[:, :, 8] - cuts["t19"]) * (~a["r19"])[None, :]
    klo = kern(full[:, :, 0] - cuts["tlo"]) * (~a["rF"])[None, :]
    khi = kern(full[:, :, 0] - cuts["thi"]) * (~a["rF"])[None, :]
    J = np.zeros((len(KEYS), 4))            # columns t18, t19, tlo, thi
    d18 = -(w @ k18.mean(0)); d19 = w @ k19.mean(0)
    J[0, 0] = d18; J[1, 1] = d19
    J[4, 0] = -(w @ (a["lo"] * k18).mean(0)) / a["piL"] + (w @ (a["hi"] * k18).mean(0)) / a["piH"]
    J[4, 2] = (w @ (klo * (a["p"] - a["pL"])).mean(0)) / a["piL"]
    J[4, 3] = (w @ (khi * (a["p"] - a["pH"])).mean(0)) / a["piH"]
    J[6, 0] = d18; J[8, 0] = d18 / (w @ (~a["r18"]))
    J[9, 1] = d19; J[10, 1] = d19 / (w @ (~a["r19"]))
    return J

def cut_influence(y, x, w, valid, flat, k1, k2, cal):
    """t_hat - t = sum_i psi_i - grad . (theta_hat - theta) / g for each needed cutpoint."""
    params = npar(flat, k1, k2); n = len(w); psi = np.zeros((n, 4)); B = np.zeros((4, len(flat)))
    for a, (key, (item, k)) in enumerate(CUTS.items()):
        j = COLS3[item]; ok = valid[:, j] & np.isfinite(y[:, j]); order = 2 * cal[item]["order"]; t = cal[item]["cuts"][k]
        loc, prob, sd = mixture(params, x[ok], w[ok], j, order)
        z = (t - loc) / sd; g = prob @ (np.exp(-.5 * z * z) / np.sqrt(2 * np.pi)) / sd
        pi = (prob * ndtr(z)).reshape(int(ok.sum()), -1).sum(1)
        ind = ((y[ok, j] * 10).round() <= k) * (w[ok] / w[ok].sum())
        psi[ok, a] = (ind - pi) / g
        grad = np.zeros(len(flat)); h = 1e-5
        for q in range(len(flat)):
            v = []
            for s in (h, -h):
                ff = flat.clone(); ff[q] += s
                lo_, pr_, sd_ = mixture(npar(ff, k1, k2), x[ok], w[ok], j, order); v.append(pr_ @ ndtr((t - lo_) / sd_))
            grad[q] = (v[0] - v[1]) / (2 * h)
        B[a] = -grad / g
    return psi, B

class Reader(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("torch.storage", "_load_from_bytes"):
            return lambda data: torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"): return torch._utils._rebuild_tensor_v2
        if (module, name) == ("collections", "OrderedDict"): return OrderedDict
        raise ValueError((module, name))

def one(task):
    off, i, rep = task
    c, k1, k2, y, x, w0, folds = setup(FRAME, WEIGHTS, i)
    valid = folds >= 0; n = len(w0); w = w0 / w0.sum(); k1o = k1 + off
    res = CODE / "real_data/admissible_aic/res"
    with (res / f"{c}_K{k1o}_{k2}_rep{rep}.pkl").open("rb") as s: obj = Reader(s).load()
    comp, sc, observed, D, lam = obj[:5]; flat = obj[9].double()
    np.testing.assert_allclose(obj[10].numpy(), y, rtol=0, atol=1e-10, equal_nan=True)
    full = torch.stack(comp).numpy(); M = len(full); S = observed.numpy(); Dn = D.numpy(); p_ = S.shape[1]
    diffs = [(t - observed).numpy() for t in sc]
    params = npar(flat, k1o, k2)
    cal = fit_cutoffs(y, x, w0, valid, params, COLS3)
    ccal = {k: cal[it]["cuts"][j] for k, (it, j) in CUTS.items()}
    cfix = dict(t18=.45, t19=.35, tlo=.25, thi=.65)
    rows = []; extra = OrderedDict(offset=off, country=c, rep=rep, n=n, p=p_, K1=k1o, **{k: float(10 * v) for k, v in ccal.items()})
    extra.update({f"rate_{nm}": float(w @ ~np.isfinite(y[:, j])) for nm, j in (("G18", 7), ("G19", 8), ("G26", 16), ("G27", 12), ("F41", 0))})
    if off == 0:
        f = RAWDF.loc[RAWDF.cntry == c].reset_index(drop=True); d = f.loc[f.keep]
        Q, R = np.linalg.qr(S)
        I, _, rank, _ = np.linalg.lstsq(Dn, S, rcond=None); val, V = np.linalg.eigh((I + I.T) / 2); pos = val > 0
        SP = (S @ V[:, pos]) / val[pos]; VP = V[:, pos]
        Is = (I + I.T) / 2; fs = 1 / np.sqrt(np.abs(np.diag(Is))); vs, Vs = np.linalg.eigh(Is * fs[:, None] * fs[None, :])
        kk = np.abs(vs) > 1e-3 * np.abs(vs).max(); ST = ((S * fs[None, :]) @ Vs[:, kk]) / vs[kk]; VT = Vs[:, kk]
        extra["negative"] = int((val < 0).sum())
    psi = B = None
    for tag, cuts in (("fix", cfix), ("cal", ccal)):
        est, u, a = quantities(full, y, w, cuts)
        G = np.zeros((len(est), p_)); Gw = np.zeros_like(G)
        for t, df_ in zip(u, diffs):
            G += t.T @ df_ / (M * n); Gw += (t * w[:, None]).T @ df_ / M
        base = w[:, None] * u.mean(0)
        if tag == "cal":
            psi, B = cut_influence(y, x, w0, valid, flat, k1o, k2, cal)
            J = jacobian(full, w, cuts, a)
            base = base + psi @ J.T; G = G + J @ B; Gw = Gw + J @ B
            extra.update({f"se_{k}": float(10 * norm(psi[:, q] + Dn @ B[q] / n)) for q, k in enumerate(CUTS)})
        se = dict(rw=norm(base + Dn @ G.T / n), wd=norm(base + Dn @ Gw.T / n), direct=norm(base))
        if off == 0:
            se["design"] = pp.psu_se(f, base + Dn @ Gw.T / n)[0]
            se["score"] = norm(base + Q @ np.linalg.solve(R.T, G.T))
            se["pos"] = norm(base + SP @ (G @ VP).T / n)
            se["t1e3"] = norm(base + ST @ ((G * fs[None, :]) @ VT).T / n)
            qm = []; wm = []
            for m in range(M):
                e1, u1, _ = quantities(full[m:m + 1], y, w, cuts); qm.append(e1); wm.append(((w[:, None] * u1[0]) ** 2).sum(0))
            qm = np.array(qm); se["rubin"] = np.sqrt(np.array(wm).mean(0) + (1 + 1 / M) * qm.var(0, ddof=1))
            # "don't know" answers dropped from the denominators after imputation
            def renorm(keep):
                ww = w * keep.to_numpy(); return ww / ww.sum()
            dk = [a["avg"](v, renorm(d[nm] != 8)) for nm, v in zip(["topinfr", "btminfr", "sofrdst", "sofrwrk"], a["margins"])]
            dk += a["joint"](renorm((d.topinfr != 8) & (d.hinctnta != 88)))[0]
        for j, name in enumerate(KEYS):
            row = OrderedDict(offset=off, country=c, rep=rep, tag=tag, quantity=name, estimate=est[j])
            row.update({"se_" + k: v[j] for k, v in se.items()})
            if off == 0 and j < 6: row["exclude_DK"] = dk[j]
            rows.append(row)
        # income-group shares and the two group proportions
        extra.update({f"{tag}_share_low": a["piL"], f"{tag}_share_high": a["piH"], f"{tag}_p_low": a["pL"], f"{tag}_p_high": a["pH"]})
        if off == 0:   # ten F41 categories after imputation
            rF = a["rF"]; xx = full[:, :, 0]
            cuts10 = cal["F41"]["cuts"] if tag == "cal" else (np.arange(9) + .5) / 10
            cat = np.where(rF[None, :], np.round(np.nan_to_num(y[:, 0]) * 10)[None, :], np.searchsorted(cuts10, xx, side="left"))
            for k in range(10): extra[f"{tag}_F41_cat{k}"] = float((cat == k).mean(0) @ w)
            if tag == "fix":
                wr = w * rF / (w * rF).sum()
                for k in range(10): extra[f"obs_F41_cat{k}"] = float((np.round(np.nan_to_num(y[:, 0]) * 10) == k) @ wr)
    return rows, extra

def init():
    global FRAME, WEIGHTS, RAWDF
    FRAME, WEIGHTS = load()
    cc = list(dimensions())
    RAWDF, _, _ = pp.align(ROOT, RAW, cc)

if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    offs = [int(a) for a in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0, 1, 2]
    which = [int(a) for a in sys.argv[3].split(",")] if len(sys.argv) > 3 else list(range(29))
    reps = [int(a) for a in sys.argv[4].split(",")] if len(sys.argv) > 4 else list(range(5))
    init()
    tasks = [(o, i, r) for o in offs for i in which for r in reps]
    rows = []; extras = []
    with Pool(min(int(os.environ.get("NPROC", "100")), len(tasks))) as p:
        for k, (rs, ex) in enumerate(p.imap_unordered(one, tasks)):
            rows += rs; extras.append(ex); print(ex["offset"], ex["country"], ex["rep"], "done", k + 1, flush=True)
    pd.DataFrame(rows).sort_values(["offset", "country", "rep", "tag", "quantity"]).to_csv(out / "calib_long.csv", index=False, float_format="%.12g")
    pd.DataFrame(extras).sort_values(["offset", "country", "rep"]).to_csv(out / "calib_extra.csv", index=False, float_format="%.12g")
