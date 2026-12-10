"""Fit not-MIWAE to one Study IV replicate under one missingness model and save results.
usage: python run_s4.py REP MASK [N_ITER] [L]      MASK in {oracle, wrong, none}
  oracle: missingness of every item depends on y1 (the true form)
  wrong:  missingness of every item depends on y2 (misspecified form)
  none:   no missingness model (MIWAE, assumes ignorable missingness)
Environment: S4_OUT (output folder, default res), S4_DATA_DIR (folder holding the
data_REP.pkl files written by simu4_20/simu4_gen.py; if set, the saved data are used and
compared with the data regenerated here from the seeds)."""
import json, os, pickle, sys, time
import torch
from s4_data import replicate, N_CONT, N_BIN
from notmiwae import NotMIWAE, fit, impute, rubin

rep, mask = int(sys.argv[1]), sys.argv[2]
n_iter = int(sys.argv[3]) if len(sys.argv) > 3 else 100_000
L = int(sys.argv[4]) if len(sys.argv) > 4 else 10_000
out_dir = os.environ.get("S4_OUT", "res")
os.makedirs(out_dir, exist_ok=True)
torch.set_num_threads(1)

full, masked = replicate(rep)
data_check = "not checked"
if os.environ.get("S4_DATA_DIR"):
    with open(os.path.join(os.environ["S4_DATA_DIR"], f"data_{rep}.pkl"), "rb") as f:
        saved = pickle.load(f)["responses_masked"].double()
    same = saved.shape == masked.shape and torch.equal(saved.isnan(), masked.isnan()) and torch.allclose(
        torch.nan_to_num(saved), torch.nan_to_num(masked), atol=1e-12)
    data_check = "identical to saved data" if same else "DIFFERENT from saved data"
    if not same:
        raise SystemExit(f"replicate {rep}: regenerated data differ from the saved file")

s = (~masked.isnan()).float()
x = torch.nan_to_num(masked, nan=0.0).float()
# standardise the continuous items with their observed mean and sd
obs_mean = torch.stack([x[s[:, j] == 1, j].mean() for j in range(N_CONT)])
obs_sd = torch.stack([x[s[:, j] == 1, j].std() for j in range(N_CONT)])
x[:, :N_CONT] = (x[:, :N_CONT] - obs_mean) / obs_sd * s[:, :N_CONT]

driver = {"oracle": 0, "wrong": 1, "none": None}[mask]
torch.manual_seed(1000 + rep)
model = NotMIWAE(N_CONT, N_BIN, mask=None if driver is None else "driver", driver=driver)
t0 = time.time()
trace = fit(model, x, s, n_iter=n_iter, seed=rep, log_every=max(n_iter // 20, 1))
t_fit = time.time() - t0
x_dec, x_draw, x_mi = impute(model, x, s, L=L, M=20, seed=rep)
t_all = time.time() - t0


def back(a):  # back to the original scale
    a = a.clone().double()
    a[..., :N_CONT] = a[..., :N_CONT] * obs_sd.double() + obs_mean.double()
    return a


x_dec, x_draw, x_mi = back(x_dec), back(x_draw), back(x_mi)
est_mi, var_mi = rubin(x_mi)
miss = s == 0
rmse = lambda a: [float((a - full)[miss[:, j], j].pow(2).mean().sqrt()) for j in range(N_CONT)]
res = {
    "rep": rep, "mask": mask, "n_iter": n_iter, "L": L, "n": int(x.shape[0]), "data_check": data_check,
    "est_decoder_mean": x_dec.mean(0).tolist(),  # single imputation, equation (17), as in the authors' script
    "est_draw_mean": x_draw.mean(0).tolist(),    # single imputation, equation (15) for the driver item
    "est_mi": est_mi.tolist(), "se_mi": var_mi.sqrt().tolist(),  # M = 20 draws, Rubin's rules
    "imp_rmse_decoder_mean": rmse(x_dec), "imp_rmse_draw_mean": rmse(x_draw),
    "complete_data_mean": full.mean(0).tolist(),
    # missingness model on the original scale: P(item j missing | y) = sigmoid(a_j + b_j * y_driver)
    "mask_b": None if driver is None else (-model.mask_w / obs_sd[driver]).tolist(),
    "mask_a": None if driver is None else (-model.mask_c + model.mask_w * obs_mean[driver] / obs_sd[driver]).tolist(),
    "bound_trace": trace, "seconds_fit": t_fit, "seconds_total": t_all,
}
with open(f"{out_dir}/s4_{mask}_{rep}.json", "w") as f:
    json.dump(res, f)
print(json.dumps({k: res[k] for k in ["rep", "mask", "data_check", "seconds_fit", "seconds_total"]}))
