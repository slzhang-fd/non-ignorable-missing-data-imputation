# not-MIWAE on Simulation Study IV

Compares not-MIWAE (Ipsen, Mattei and Frellsen, ICLR 2021) with
the proposed method on the 100 replicate datasets of Study IV (`simu4_20/`).

| File | Purpose |
|---|---|
| `notmiwae.py` | not-MIWAE in PyTorch, following the authors' TensorFlow code (github.com/nbip/notMIWAE). Adaptations: Gaussian and Bernoulli decoder outputs in one model; a "driver" missingness model, P(item j observed given y) = sigmoid(c_j + w_j y_d), a special case of the authors' linear model. |
| `s4_data.py` | Study IV data generator, copied from `simu4_20/simu4_gen.py` (seed 0 for parameters, seed r for replicate r), and the exact population means. |
| `run_s4.py`, `run_s4.sh` | One fit per replicate and missingness model: `oracle` (driver y1, the true form), `wrong` (driver y2), `none` (MIWAE, ignorable). With `S4_DATA_DIR` set, the saved `data_r.pkl` is compared with the regenerated data and the run stops if they differ. |
| `summarize_s4.py` | Bias, RMSE and coverage for the item means, next to Studies IV-1 and IV-2. |
| `validate_wine.py`, `run_wine.sh` | Check against the paper: white wine experiment of the authors' `task01.py`. Paper values (Table 1): MIWAE 1.55, linear 1.37, self-masking 1.04, self-masking known 1.04. Uses `data/wine/winequality-white.csv`. |

Settings as in the authors' UCI experiments: two hidden layers of 128 tanh units, latent
dimension p - 1, K = 20, Adam with learning rate 0.001, batch size 16, 100,000 iterations,
10,000 importance samples for imputation. Continuous items are standardised with their
observed mean and standard deviation. M = 20 imputations by sampling importance resampling.

The authors' repository has no licence file, so none of their code is copied here.
