"""Check this implementation against the paper: the white wine experiment of the authors'
script task01.py (Table 1 of Ipsen et al., 2021). Self-masking MNAR in the first D/2
features: a value above the feature mean is set to missing. Imputation RMSE on the
standardised scale, weighted decoder means with L = 10000 (as in the authors' utils.py).
Paper, white wine (mean over 5 runs): MIWAE 1.55; not-MIWAE linear ('agnostic') 1.37,
self-masking 1.04, self-masking known 1.04.
usage: python validate_wine.py winequality-white.csv MASK SEED   MASK in {none, linear, selfmasking, selfmasking_known}"""
import json, sys, time
import numpy as np
import torch
from notmiwae import NotMIWAE, fit, impute

path, mask, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
n_iter = int(sys.argv[4]) if len(sys.argv) > 4 else 100_000
torch.set_num_threads(1)
data = np.genfromtxt(path, delimiter=";", skip_header=1)[:, :-1]  # drop the quality score
N, D = data.shape
data = (data - data.mean(0)) / data.std(0)
rng = np.random.default_rng(seed)
data = data[rng.permutation(N)]
xnan = data.copy()
half = D // 2
xnan[:, :half][xnan[:, :half] > xnan[:, :half].mean(0)] = np.nan
s = torch.tensor(~np.isnan(xnan), dtype=torch.float32)
x = torch.tensor(np.nan_to_num(xnan), dtype=torch.float32)
full = torch.tensor(data, dtype=torch.float32)

torch.manual_seed(seed)
model = NotMIWAE(D, 0, mask=None if mask == "none" else mask, n_latent=D - 1, n_hidden=128)
t0 = time.time()
fit(model, x, s, n_iter=n_iter, batch_size=16, K=20, seed=seed)
x_dec, x_draw, _ = impute(model, x, s, L=10_000, M=1, seed=seed)
rmse = lambda a: float((((a - full) ** 2) * (1 - s)).sum().div((1 - s).sum()).sqrt())
print(json.dumps({"mask": mask, "seed": seed, "N": N, "D": D, "missing_rate": float(1 - s.mean()),
                  "rmse_decoder_mean": rmse(x_dec), "rmse_draw_mean": rmse(x_draw),
                  "seconds": time.time() - t0}))
