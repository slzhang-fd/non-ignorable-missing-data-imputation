# Additional simulation studies

This folder holds the simulation studies added in revision. The run order on a cluster is in the main
`README.md`; the commands below run single replicates from this folder.

1. `study2_ml/` (Figures S14 and S15): data from the non-ignorable model of Study II, analysed with
   - the proposed method with the ignorable model,
   - the proposed method with the non-ignorable model,
   - missForest (random-forest single imputation),
   - random-forest MICE with Rubin's variance.

2. `direct_covariate/` (Figures S17 and S18): the direct-covariate study, with
   - the full model, where `W_alpha` is unrestricted,
   - the restricted model, where `W_alpha[:, 1:] = W_beta @ B_eta`.

3. `notmiwae_study4/` (Figure S16): the comparison with not-MIWAE, described in its own `README.md`.

The scripts import the method libraries `depend_funcs.py`, `depend_funcs_ignorable.py` and
`depend_funcs_nonignorable.py` from `code/`, two levels above each script. If the libraries are elsewhere, set

```bash
export PROJECT_ROOT=/path/to/the/folder/with/the/libraries
```

## Comparison with missForest and RF-MICE

Generate the data of a replicate:

```bash
SLURM_ARRAY_TASK_ID=1 python study2_ml/simu2_gen.py
```

Run the four methods on it:

```bash
SLURM_ARRAY_TASK_ID=1 python study2_ml/simu2_prop_ign.py
SLURM_ARRAY_TASK_ID=1 python study2_ml/simu2_prop_nonign.py
SLURM_ARRAY_TASK_ID=1 python study2_ml/simu2_missforest.py
SLURM_ARRAY_TASK_ID=1 python study2_ml/simu2_rfmice.py
```

For array jobs, use the same array range for all five scripts. To collect the results:

```bash
python study2_ml/collect_simu2_ml.py
```

For a quick test, the numbers of iterations, imputations and trees can be reduced:

```bash
FIT_ADAM=50 FIT_SA=50 INFER_M=20 MIS_COPIES=3 python study2_ml/simu2_prop_nonign.py
RF_TREES=20 RF_MAX_ITER=3 MICE_M=5 python study2_ml/simu2_rfmice.py
```

## Direct-covariate study

`DIRECT_STRENGTH` is the size of the direct effects (delta). The paper reports delta = 0.3.

```bash
DIRECT_STRENGTH=0.3 SLURM_ARRAY_TASK_ID=1 python direct_covariate/simu_cov_gen.py
DIRECT_STRENGTH=0.3 SLURM_ARRAY_TASK_ID=1 python direct_covariate/simu_cov_full.py
DIRECT_STRENGTH=0.3 SLURM_ARRAY_TASK_ID=1 python direct_covariate/simu_cov_restricted.py
```

To collect the results:

```bash
python direct_covariate/collect_simu_cov.py --strengths 0.3
```

## True values used in the summaries

Each data file stores `true_mean_sample`, the mean of the complete data of the replicate after rows with all
values missing are removed. With `N_TRUTH` set, the data file also stores a Monte Carlo population mean,
`true_mean_population`, from that number of draws:

```bash
N_TRUTH=200000 SLURM_ARRAY_TASK_ID=1 python study2_ml/simu2_gen.py
```

The collect scripts use `true_mean_population` when it is stored and `true_mean_sample` otherwise. The option
`--use-sample-truth` selects `true_mean_sample` in either case.

## Output files

Comparison with missForest and RF-MICE:

```text
study2_ml/data2_ml/data_<rep>.pkl
study2_ml/res2_ml/prop_ign/res_<rep>.pkl
study2_ml/res2_ml/prop_nonign/res_<rep>.pkl
study2_ml/res2_ml/missforest/res_<rep>.pkl
study2_ml/res2_ml/rfmice/res_<rep>.pkl
study2_ml/summary_simu2_ml/grouped_summary.csv
study2_ml/summary_simu2_ml/per_variable_summary.csv
```

Direct-covariate study:

```text
direct_covariate/data_cov/delta_0p300/data_<rep>.pkl
direct_covariate/res_cov/delta_0p300/full/res_<rep>.pkl
direct_covariate/res_cov/delta_0p300/restricted/res_<rep>.pkl
direct_covariate/summary_cov/grouped_summary.csv
direct_covariate/summary_cov/per_variable_summary.csv
```
