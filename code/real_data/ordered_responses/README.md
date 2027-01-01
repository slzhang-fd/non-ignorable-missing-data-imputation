# Ordered responses (Supplement D.9, Table S11)

This folder holds the comparison of three treatments of the ordered items G14a, G17a, G18, G19, G20 and F41:
the main specification with calibrated cutpoints, the main specification with fixed cutoffs, and the
alternative specification with ordinal logistic models. Panel A of Table S11 masks 10% of the eligible observed
answers to each item within each country, fits the model to the remaining answers and predicts the masked
ones. Panel B applies the three treatments to the original sample.

| Path | Contents |
|---|---|
| `scripts/` | Masks (`design.py`), masked fits of the main specification (`masked_fit.py`, `run.sh`), scoring with fixed cutoffs (`cut_stats.py`, `cut_runs.py`, `run_cuts.sh`), collection of the cluster output (`collect.py`, `collect_cuts.py`, `chain_log_check.py`) and summaries (`baseline.py`, `validate.py`, `summarize.py`) |
| `calibration/scripts/` | Calibrated cutpoints (`calibrate.py`), the ordinal alternative (`ordered.py`), their runs on masked answers and on the original sample (`run_solution.py`, `archive_totals.py`, `country_boundaries.py`, `level_check.py` and the `.sh` job scripts), and summaries (`comparison.py`, `table_thresholds.py`, `level_summary.py`, `verify_calibration.py`) |
| `cutoff/scripts/` | Summary of the fixed cutoffs over the ten folds (`summarize_cuts.py`) |
| `checks/`, `calibration/checks/`, `cutoff/checks/` | Output of the authors' cluster runs, aggregated by country and fit |
| `results/`, `calibration/results/`, `cutoff/results/` | Summary tables written by the commands below |

Table S11 reads `calibration/results/first_comparison.csv` (Panel A; method `calibrated` is Main, `raw` is Fixed,
`ordinal` is Alternative; the mean of Main uses the unrounded scores, rows `raw`) and
`calibration/results/application.csv` together with `output/ess/calibrated_cutpoints/` (Panel B). The results
for masked G18-F41 pairs quoted in Supplement D.9 are in `cutoff/results/gap.csv` (income-group gap over the ten
folds, rows `crossfit`, column `calibrated`), `results/pairs.csv` (correlation over the ten folds, rows
`crossfit`, `respondent`) and `calibration/results/holdout_pairs.csv` (first fold, both specifications).

## Summaries from the included files (a laptop, a few minutes)

```bash
export REPRO=/path/to/reproducibility_materials
cd $REPRO/code/real_data/ordered_responses
python3 scripts/design.py > checks/masks.csv          # masks: a function of country, item, fold and seed
python3 scripts/baseline.py
python3 scripts/validate.py
python3 scripts/summarize.py
python3 calibration/scripts/comparison.py
python3 calibration/scripts/table_thresholds.py
python3 calibration/scripts/verify_calibration.py
python3 calibration/scripts/level_summary.py
python3 cutoff/scripts/summarize_cuts.py
```

## Fits (a cluster)

Use the environment of `environment/environment.yml`. In an empty working directory, place the Python and Slurm
scripts of `scripts/` at the top level and those of `calibration/scripts/` in a subfolder `calibration`. Set
`REPRO` to the root of these materials and `PY` to the Python interpreter of the environment. The runs on the
original sample (`run_cuts.sh --archive`, `archive_totals.sh`, `boundaries.sh`) read the saved fits of the
application in `code/real_data/admissible_aic/res`.

```bash
mkdir -p out logs cut_out calibration/out calibration/logs calibration/country_summary calibration/boundaries calibration/levels
sbatch --time=03:00:00 --array=0-811%96 run.sh --batch       # 812 masked fits; tasks 0-289 are the first fold
sbatch --array=0-57%16 run_cuts.sh                           # fixed cutoffs, first two folds
sbatch --array=0-28%8 run_cuts.sh --archive                  # fixed cutoffs, original sample
cd calibration
sbatch --array=0-28%16 run_solution.sh calibrated --fold 1
sbatch --array=0-28%16 run_solution.sh ordinal --fold 1
sbatch --array=0-28%16 run_solution.sh ordinal --fold 0      # ordinal alternative, original sample
sbatch --array=0-28%8 archive_totals.sh
sbatch --array=0-28%8 boundaries.sh                          # after archive_totals.sh has finished
sbatch --array=0-57%16 level_check.sh                        # after the two run_solution.sh jobs of fold 1
"$PY" collect_solution.py && "$PY" country_boundaries.py pack && "$PY" level_check.py pack
cd ..
"$PY" collect.py && "$PY" chain_log_check.py && "$PY" collect_cuts.py
```

The collection scripts write the files of `checks/`, `calibration/checks/` and `cutoff/checks/`. Masks and fits are
seeded by country, item, fold and fit, so the scripts regenerate the masks used in the paper; results of a new
run agree with the reported ones up to Monte Carlo error. `sbatch --array=4,17,33,46 run.sh --batch --quick` is
a short trial of the masked fits.
