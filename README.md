# Reproducibility materials

Code, data and results for the paper "Cross-National Perceptions of Justice and Fairness: A Multiple Imputation
Analysis Using a Latent Variable Model for Non-ignorable Missingness".

The materials have two layers.

1. **From the included result files (a laptop, a few minutes).** Every simulation figure of the paper and the
   sensitivity figure of the application can be redrawn from small result files in `output/` with one command,
   `bash reproduce_figures.sh`.
2. **From scratch (a computing cluster).** The simulation studies and the model fits of the application are run as
   Slurm array jobs, one replicate or one country per task. All code, the data and the run order are given below.
   The full workflow takes several thousand core hours, so it is not feasible on a desktop machine.

## Contents

| Path | Contents |
|---|---|
| `README.md` | This file |
| `LICENSE` | GNU General Public License, version 3 (code) |
| `reproduce_figures.sh` | Redraws the simulation figures and the sensitivity figure from the files in `output/` |
| `environment/` | `environment.yml` (conda environment used for the application and for the simulations added in revision) and `requirements_studies_I-III.txt` (package versions used for Simulation Studies I to III) |
| `data/` | The analysis files of the application (European Social Survey, round 9), the script that builds them from the public ESS file, the data dictionary (`data/README.md`), and a public data set used to validate one competing method |
| `code/` | Method implementation, simulation studies and data analysis (see "Code") |
| `output/` | Result files from the authors' runs (see "Output") |

## Software

Python 3.11 with PyTorch, NumPy, SciPy, pandas, polyagamma, pypolyagamma, scikit-learn, matplotlib and seaborn.
The versions are in `environment/environment.yml`; the main ones are Python 3.11.15, torch 2.6.0, numpy 2.2.6,
polyagamma 2.0.2, pypolyagamma 1.2.3, pandas 2.3.3, scipy 1.13.1, scikit-learn 1.8.0, matplotlib 3.10.8 and
seaborn 0.13.2. References for these packages are given at the end of this file.

```bash
conda env create -f environment/environment.yml
conda activate survey
```

`pypolyagamma` is needed only by the code of the application (`code/real_data/`, through
`code/depend_funcs_ig_poly.py`). It is built from source when it is installed: a C and C++ compiler is needed, and
its installer downloads the GSL library, so the machine needs internet access at that point.

Simulation Studies I to III were run with torch 2.0.1, numpy 1.23.5 and polyagamma 1.3.5. These versions are
listed in `environment/requirements_studies_I-III.txt`, which recreates the environment of these studies. Their
scripts also run in the environment above and generate the same data sets.

All computations use one CPU core per task and no GPU. The jobs were run on a single 192-core node (Slurm 25.05,
Ubuntu 22.04) and, for Studies I to III, on a 64-core node.

## Quick start: figures from the included results

```bash
bash reproduce_figures.sh
```

The script needs only numpy, pandas, torch, matplotlib and seaborn, and writes to `output/figures/`, using the
file names of the manuscript (one exception: Figure S15 is `simu_ML/fig_coverage_bar.pdf` here). Set `PYTHON` to
the interpreter of the environment if it is not `python3`.

## Which script produces which result

Numbers are those of the main paper and of the Supplement (S). "Summaries" means the per-replicate files in
`output/simulation_summaries/` and "small results" the files in `output/simulation_results/`.

### Simulation studies

| Paper item | Study | Fitting scripts (cluster), in `code/` | Summary step | Figure script | Figure files in `output/figures/` |
|---|---|---|---|---|---|
| Fig. S2, S5 | I-1: ignorable truth, ignorable model | `simu_ignorable.py` (`run_study1_1.sh`) | `simu_ign_summary.py` | `figures/simulation_figures.py` | `simu1_1_figures/`, `simu_R2/simu1_1_*` |
| Fig. S3, S6 | I-2: ignorable truth, non-ignorable model | `simu2/simu2_3.py` (`run_study1_2.sh`) | `simu2/simu2_3_summary.py` | same | `simu1_2_figures/`, `simu_R2/simu1_2_*` |
| Fig. 3 (top), S7 | II-1: non-ignorable truth, ignorable model | `simu2/simu2_1.py` (`run_study2_1.sh`) | `simu2/simu2_summary.py` | same | `simu2_1_figures/`, `simu_R2/simu2_1_*` |
| Fig. 3 (bottom), S8 | II-2: non-ignorable truth, non-ignorable model | `simu2/simu2_2.py` (`run_study2_2.sh`) | `simu2/simu2_2_summary.py` | same | `simu2_2_figures/`, `simu_R2/simu2_2_*` |
| Fig. S4, S9; Tables S1, S2 | III: graphical-model truth, non-ignorable model with K1 = 1 and 4 | `simu3/gen_params.py`, `simu3/simu3_1.py` (`run_study3_nonignorable.sh`) | `simu3/simu3_1_summary.py` | same | `simu3_1_figures/`, `simu_R2/simu3_1_*` |
| Fig. S10, S11 | III: same data, ignorable model | `simu3/simu3_2.py` (`run_study3_ignorable.sh`) | `simu3/simu3_2_summary.py` | same | `simu3_2_figures/`, `simu_R2/simu3_2_*` |
| Fig. S12, S13 | IV: outcome-dependent missingness | `simu4_20/simu4_gen.py`, `simu4_1.py`, `simu4_2.py` (`run4_gen.sh`, `run4_1.sh`, `run4_2.sh`) | `simu4_20/simu4_1_summary.py`, `simu4_2_summary.py` | same | `simu5_MNAR/`, `simu_R2/simu4_*` |
| Fig. S14, S15 | Comparison with missForest and RF-MICE | `simu_revision/study2_ml/simu2_gen.py`, `simu2_prop_ign.py`, `simu2_prop_nonign.py`, `simu2_missforest.py`, `simu2_rfmice.py` (`run_simu2_*.sh`) | none (small results) | `simu_revision/study2_ml/summarize_simu2_ml.py` | `simu_ML/fig_bias_boxplot.pdf`, `simu_ML/fig_coverage_bar.pdf` |
| Fig. S16 | Comparison with not-MIWAE | `simu_revision/notmiwae_study4/run_s4.py` (`run_s4.sh`), on the data of Study IV | `simu_revision/notmiwae_study4/summarize_s4.py` | `figures/notmiwae_figure.py` | `simu_notMIWAE/fig_s4_notmiwae.pdf` |
| Fig. S17, S18 | Direct covariate effects, delta = 0.3 | `simu_revision/direct_covariate/simu_cov_gen.py`, `simu_cov_full.py`, `simu_cov_restricted.py` (`run_simu_cov_*.sh`) | none (small results) | `simu_revision/direct_covariate/summarize_simu_cov.py` | `simu_direct_covariate/fig_bias_boxplot_delta_0p300.pdf`, `fig_coverage_bar_delta_0p300.pdf` |

Tables S1 and S2 list the parameters of the graphical model of Study III, which are stored in
`code/simu3/params.pkl` (written by `gen_params.py`).

### Application (European Social Survey)

All scripts are in `code/real_data/`. The output files of the authors' run are in `output/ess/`.

| Paper item | Script | Output of the authors' run |
|---|---|---|
| Table 1, Tables S3, S4 | `descriptives/make_descriptive_tables.py` | `tables/table1_summary_statistics.csv`, `tableS3_covariates.csv`, `tableS4_nonresponse_by_country.csv` |
| Table S5, selected dimensions (Supplement D.3) | `per_country_selection/fit_extension.py` (`run_extension.sh`), `summarize_extension.py`, `all_countries_table.py` | `dimension_selection/` |
| Model fits for all results below | `admissible_aic/real_analysis_admissible.py` (`run_admissible.sh`) | not included (7.9 GB) |
| Fig. 4, 5, S19, S20 | `admissible_aic/post_analysis_admissible.py` | `figures/equality.png`, `top_income.png`, `equity.png`, `bottom_income.png`, with the numbers in CSV files of the same name |
| Fig. 6 | `admissible_aic/self_interest_admissible.py 0 1 2 3 4` | `figures/self_interest_gap_forest_cc_vs_mnar_low02_high_07.png` and `.csv` |
| Fig. S22 | `admissible_aic/post_analysis4_admissible.py` | `figures/correlation_family_income_and_topinfr.png` and `.csv` |
| Table 2, Fig. S21 | `admissible_aic/nonresponse_decomp_admissible.py 0 1 2 3 4`, then `make_g18_distortion_table.py` | `tables/top8_g18_complete_case_distortions.tex`, `script_outputs/nonresponse_decomp_results/` |
| Table S6 and the pooled p-value | `admissible_aic/mar_lr_test/mnar_mar_fit.py`, `mnar_mar_fit_multi.py`, `mnar_mar_fit_extended.py` (`run_mnar_mar*.sh`), then `compute_lr_test.py`, `make_lr_test_table.py`, `compute_panel_lr.py` | `lr_test/` |
| Fig. S23 (Supplement D.5) | `admissible_aic/real_analysis_admissible.py` with `K1_OFFSET=1` and `2`, then `sensitivity_K1/summarize_K1_sensitivity.py` and `../figures/k1_sensitivity_figure.py` | `sensitivity_K1/`, `../figures/real_res_R2/r24_fig_sens.pdf` |

`output/ess/script_outputs/` holds everything the post-analysis scripts wrote in the authors' run.

Figures 1, 2 and S1 are diagrams of the model and of the simulation settings. They show no results and are not
part of these materials.

## Code

| Path in `code/` | Contents |
|---|---|
| `depend_funcs.py`, `depend_funcs_ignorable.py`, `depend_funcs_nonignorable.py` | The method for continuous and binary variables: data generators, Pólya-Gamma samplers, stochastic approximation, the imputation and inference classes, and the analysis models. Used by all simulation studies |
| `depend_funcs_ig_poly.py` | The method for continuous, binary and ordinal variables with covariates. Used by the application |
| `plot_funcs.py` | Plotting functions of the application |
| `pg_sampler.py` | Pólya-Gamma draws from a seeded generator, used by the libraries above |
| `summary_io.py` | Writes the per-replicate summaries of the simulation studies |
| `simu_ignorable.py`, `simu_ign_summary.py`, `simu2/`, `simu3/`, `simu4_20/` | Simulation Studies I to IV |
| `simu_revision/` | The comparisons with missForest, RF-MICE and not-MIWAE (competing methods are implemented in `common/rf_impute_utils.py` and `notmiwae_study4/notmiwae.py`) and the direct-covariate study |
| `real_data/` | The application |
| `figures/` | Figure scripts that read the files in `output/` |
| `setup_dirs.sh` | Creates the result and log folders and copies the two ESS analysis files into `real_data/` |

## Full workflow

Run `bash setup_dirs.sh` once in `code/`. All job scripts are Slurm array scripts with one CPU per task. They call
`${PYTHON:-python3.11}`, so set `PYTHON` to the interpreter of the environment before submitting, for example
`export PYTHON=$CONDA_PREFIX/bin/python3.11`. The commands below are run from the folder of the script.

### Seeds

- **Simulated data.** The true parameters of each simulation study are generated with seed 0 and the data of
  replicate `r` with seed `r` (the array task id), so the scripts regenerate the data sets used in the paper.
- **Model fits.** In the simulation studies the fit of replicate `r` uses seed `r` for torch and for the
  generator of the Pólya-Gamma variables (`code/pg_sampler.py`). missForest, RF-MICE and not-MIWAE are seeded by
  the replicate number as well. In the application the fit of country `c` and repetition `rep` uses seed
  `c + rep`. The estimation algorithms are stochastic, so the results of a new run agree with the reported ones
  up to Monte Carlo error.
- **True values.** The true values of the marginal and conditional means are computed by Monte Carlo from one
  million draws (ten million in Study I-1); the summary scripts use seed 0. The values used for the figures are
  stored in `output/simulation_summaries/`.

### Simulation Studies I to IV (100 replicates each)

```bash
cd code
sbatch --array=1-100 run_study1_1.sh                               # I-1
cd simu2
sbatch --array=1-100 run_study1_2.sh                               # I-2
sbatch --array=1-100 run_study2_1.sh                               # II-1
sbatch --array=1-100 run_study2_2.sh                               # II-2
cd ../simu3
for k in 1 4; do
  N_ETA=$k sbatch --array=1-100 run_study3_nonignorable.sh         # III, non-ignorable model, K1 = 1 and 4
  N_ETA=$k sbatch --array=1-100 run_study3_ignorable.sh            # III, ignorable model
done
cd ../simu4_20
sbatch --array=1-100 run4_gen.sh                                   # IV: data first
sbatch --array=1-100 run4_1.sh                                     # IV-1, ignorable model
sbatch --array=1-100 run4_2.sh                                     # IV-2, non-ignorable model
```

When the jobs have finished, the summary scripts read the raw results and write the per-replicate estimates,
standard errors and true values to `output/simulation_summaries/`. `ANALYSIS_INDEX=1` gives the marginal means and
`ANALYSIS_INDEX=2` the conditional means.

```bash
cd code
for a in 1 2; do
  ANALYSIS_INDEX=$a python3.11 simu_ign_summary.py
  (cd simu2 && for s in simu2_3_summary.py simu2_summary.py simu2_2_summary.py; do ANALYSIS_INDEX=$a python3.11 $s; done)
  (cd simu3 && for k in 1 4; do for s in simu3_1_summary.py simu3_2_summary.py; do N_ETA=$k ANALYSIS_INDEX=$a python3.11 $s; done; done)
done
(cd simu4_20 && python3.11 simu4_1_summary.py && python3.11 simu4_2_summary.py)
python3.11 figures/simulation_figures.py
```

### Comparisons with other methods and the direct-covariate study (100 replicates each)

```bash
cd code/simu_revision/study2_ml
sbatch --array=1-100 run_simu2_gen.sh                              # data first
for m in prop_ign prop_nonign missforest rfmice; do sbatch --array=1-100 run_simu2_$m.sh; done
cd ../direct_covariate
DIRECT_STRENGTH=0.3 sbatch --array=1-100 run_simu_cov_gen.sh       # data first
DIRECT_STRENGTH=0.3 sbatch --array=1-100 run_simu_cov_full.sh
DIRECT_STRENGTH=0.3 sbatch --array=1-100 run_simu_cov_restricted.sh
cd ../notmiwae_study4                                              # needs the data of Study IV
for mask in oracle wrong none; do sbatch --array=1-100 --export=ALL,MASK=$mask run_s4.sh; done
sbatch --array=1-20 run_wine.sh                                    # check against the published not-MIWAE results
python3.11 summarize_s4.py res ../../simu4_20/res                  # writes summary_s4.csv and errors_s4.json
```

The result files of these studies are small. Those of the authors' runs are in `output/simulation_results/`, and
`reproduce_figures.sh` shows how the figure scripts are called on them. See also `code/simu_revision/README.md`
and `code/simu_revision/notmiwae_study4/README.md`.

### Application

The two analysis files are in `data/ess/`; `data/README.md` describes them and how to rebuild them from the public
ESS file.

```bash
cd code/real_data/descriptives && python3.11 make_descriptive_tables.py            # Tables 1, S3, S4

cd ../per_country_selection                                                        # 1. dimension selection
sbatch --array=0-364 run_extension.sh
python3.11 summarize_extension.py && python3.11 all_countries_table.py

cd ../admissible_aic                                                               # 2. final fits: 29 countries, 5 fits each
for rep in 0 1 2 3 4; do sbatch --array=0-28 run_admissible.sh $rep; done

python3.11 post_analysis_admissible.py                                             # 3. figures and tables
python3.11 post_analysis4_admissible.py
python3.11 self_interest_admissible.py 0 1 2 3 4
python3.11 nonresponse_decomp_admissible.py 0 1 2 3 4 && python3.11 make_g18_distortion_table.py

cd mar_lr_test                                                                     # 4. likelihood-ratio tests
sbatch --array=0-28 run_mnar_mar.sh
sbatch --array=0-69 run_mnar_mar_multi.sh
sbatch --array=0-54 run_mnar_mar_extended.sh
python3.11 compute_lr_test.py && python3.11 make_lr_test_table.py && python3.11 compute_panel_lr.py

cd ..                                                                              # 5. sensitivity to the number of factors
for off in 1 2; do for rep in 0 1 2 3 4; do K1_OFFSET=$off sbatch --array=0-28 run_admissible.sh $rep; done; done
python3.11 ../sensitivity_K1/summarize_K1_sensitivity.py
python3.11 ../../figures/k1_sensitivity_figure.py
```

Step 1 writes `per_country_selection/results_extension/summary_extension.pkl`, from which the later steps read the
selected dimensions. The file of the authors' run is included, so steps 2 to 5 can be run without repeating the
sweep. Standard errors of a country are the median over its five fits (`SE_AGG=median`, the default).

### Run times

Measured in the authors' runs, per task on one core:

| Task | Number of tasks | Time per task |
|---|---|---|
| Final fit of one country (application) | 145 | 7.3 hours on average, up to 16.5 hours |
| Fit with one or two more factors (sensitivity analysis) | 290 | 10 to 11 hours on average, up to 28 hours |
| Proposed method, non-ignorable model, one replicate of the comparison study | 100 | about 2.6 hours |
| RF-MICE, one replicate | 100 | about 2.4 hours |
| missForest, one replicate | 100 | 4 to 5 minutes |
| Direct-covariate study, one fit | 200 | about 3.7 hours |
| not-MIWAE, one fit | 300 | about 7 minutes |

The replicates of Studies I to IV take a few hours each, like the proposed method in the comparison study, and the
fits of the dimension-selection sweep and of the likelihood-ratio tests take as long as the final fits. The
post-analysis and summary scripts take minutes.

## Output

| Path in `output/` | Contents |
|---|---|
| `simulation_summaries/*.json` | Studies I to IV: for each replicate the estimates and standard errors of the marginal and conditional means, and the true values (`est`, `se`, `truth`; for Study IV also the exact population means, `truth_exact`) |
| `simulation_results/study2_ml/`, `direct_covariate/` | Raw result of every replicate and method (Python pickle files holding the estimates, variances and run time) |
| `simulation_results/notmiwae_study4/` | `per_replicate/` (one JSON file per fit), `summary_s4.csv` and `errors_s4.json` (written by `summarize_s4.py`) |
| `ess/` | Outputs of the application, as listed above |
| `figures/` | The figures written by `reproduce_figures.sh` in the authors' run, under the file names of the manuscript |
| `tables/simulation_coverage_by_parameter.csv` | Coverage rates behind the coverage panels of Studies I to IV |

The raw results of Studies I to IV (about 70 GB for Studies I to III alone) and the model fits of the application (about 28 GB with the
sensitivity analysis) are not included because of their size.

## Licences

The code is released under the GNU General Public License, version 3 (`LICENSE`). The ESS analysis files are
adapted from ESS round 9, edition 3.2, and are distributed under CC BY-NC-SA 4.0; the wine quality data are
distributed under CC BY 4.0. See `data/README.md`.

## Software references

- Bleki, Z. polyagamma: efficiently generate samples from the Pólya-Gamma distribution using a NumPy/SciPy
  compatible interface. https://github.com/zoj613/polyagamma
- Harris, C. R., Millman, K. J., van der Walt, S. J., et al. (2020). Array programming with NumPy. Nature, 585,
  357-362.
- Hunter, J. D. (2007). Matplotlib: a 2D graphics environment. Computing in Science & Engineering, 9(3), 90-95.
- Linderman, S. W. pypolyagamma: fast C++ and Python Pólya-gamma random variate generation.
  https://github.com/slinderman/pypolyagamma
- McKinney, W. (2010). Data structures for statistical computing in Python. Proceedings of the 9th Python in
  Science Conference, 56-61.
- Paszke, A., Gross, S., Massa, F., et al. (2019). PyTorch: an imperative style, high-performance deep learning
  library. Advances in Neural Information Processing Systems, 32, 8024-8035.
- Pedregosa, F., Varoquaux, G., Gramfort, A., et al. (2011). Scikit-learn: machine learning in Python. Journal of
  Machine Learning Research, 12, 2825-2830.
- Virtanen, P., Gommers, R., Oliphant, T. E., et al. (2020). SciPy 1.0: fundamental algorithms for scientific
  computing in Python. Nature Methods, 17, 261-272.
- Waskom, M. L. (2021). seaborn: statistical data visualization. Journal of Open Source Software, 6(60), 3021.
