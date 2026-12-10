# Additional simulation studies

This folder holds two simulation studies of the Supplement:

1. `study2_ml/`: Study II non-ignorable DGP with ML comparators:
   - proposed ignorable fit
   - proposed non-ignorable fit
   - missForest-style random-forest single imputation
   - random-forest MICE with Rubin variance

2. `direct_covariate/`: direct-covariate-effect sensitivity simulation:
   - full model with unrestricted response-side `W_alpha`
   - restricted latent-only model with `W_alpha[:, 1:] = W_beta @ B_eta`

The code assumes your original project root contains:

```text
depend_funcs.py
depend_funcs_ignorable.py
depend_funcs_nonignorable.py
```

If the scripts are not placed two directory levels below the project root, set:

```bash
export PROJECT_ROOT=/path/to/original/project/root
```

The proposed-model scripts also require the same `polyagamma` package used by the original code.

## Study II ML-comparator run order

Generate data once per replication:

```bash
SLURM_ARRAY_TASK_ID=1 python study2_ml/simu2_gen.py
```

Run methods on the same generated replication:

```bash
SLURM_ARRAY_TASK_ID=1 python study2_ml/simu2_prop_ign.py
SLURM_ARRAY_TASK_ID=1 python study2_ml/simu2_prop_nonign.py
SLURM_ARRAY_TASK_ID=1 python study2_ml/simu2_missforest.py
SLURM_ARRAY_TASK_ID=1 python study2_ml/simu2_rfmice.py
```

For array jobs, use the same array range for all five scripts.  To collect:

```bash
python study2_ml/collect_simu2_ml.py
```

Useful speed controls for pilot runs:

```bash
FIT_ADAM=50 FIT_SA=50 INFER_M=20 MIS_COPIES=3 python study2_ml/simu2_prop_nonign.py
RF_TREES=20 RF_MAX_ITER=3 MICE_M=5 python study2_ml/simu2_rfmice.py
```

## Direct-covariate-effect run order

For a moderate direct-effect setting:

```bash
DIRECT_STRENGTH=0.3 SLURM_ARRAY_TASK_ID=1 python direct_covariate/simu_cov_gen.py
DIRECT_STRENGTH=0.3 SLURM_ARRAY_TASK_ID=1 python direct_covariate/simu_cov_full.py
DIRECT_STRENGTH=0.3 SLURM_ARRAY_TASK_ID=1 python direct_covariate/simu_cov_restricted.py
```

Suggested settings:

```text
DIRECT_STRENGTH=0.0   # sanity check
DIRECT_STRENGTH=0.3   # moderate direct effects
DIRECT_STRENGTH=0.6   # stronger stress test
```

Collect:

```bash
python direct_covariate/collect_simu_cov.py --strengths 0.0 0.3 0.6
```

## Truth used in summaries

By default, generated data files save `true_mean_sample`, the complete-data sample mean after removing all-missing rows.  If you want a Monte Carlo population truth saved in every data file, set `N_TRUTH`, e.g.

```bash
N_TRUTH=200000 SLURM_ARRAY_TASK_ID=1 python study2_ml/simu2_gen.py
```

The collectors use `true_mean_population` when available; otherwise they fall back to `true_mean_sample`.  Add `--use-sample-truth` to force use of the complete-data sample mean.

## Output structure

Study II:

```text
study2_ml/data2_ml/data_<rep>.pkl
study2_ml/res2_ml/prop_ign/res_<rep>.pkl
study2_ml/res2_ml/prop_nonign/res_<rep>.pkl
study2_ml/res2_ml/missforest/res_<rep>.pkl
study2_ml/res2_ml/rfmice/res_<rep>.pkl
study2_ml/summary_simu2_ml/grouped_summary.csv
study2_ml/summary_simu2_ml/per_variable_summary.csv
```

Direct covariate:

```text
direct_covariate/data_cov/delta_0p300/data_<rep>.pkl
direct_covariate/res_cov/delta_0p300/full/res_<rep>.pkl
direct_covariate/res_cov/delta_0p300/restricted/res_<rep>.pkl
direct_covariate/summary_cov/grouped_summary.csv
direct_covariate/summary_cov/per_variable_summary.csv
```
