#!/bin/bash
# Redraws the simulation figures of the paper and the sensitivity figure of the ESS analysis from the small
# result files in output/. Needs no cluster and takes a few minutes on a laptop.
#     bash reproduce_figures.sh
# Set PYTHON to the interpreter of the environment described in README.md if it is not "python3".
set -eu
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
export MPLBACKEND=Agg OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
FIG=output/figures
RES=output/simulation_results

# Studies I to IV: main paper Figure 3, Supplement Figures S2 to S13
$PY code/figures/simulation_figures.py

# Comparison with missForest and RF-MICE: Supplement Figures S14 and S15
$PY code/simu_revision/study2_ml/summarize_simu2_ml.py --res-root $RES/study2_ml --out $FIG/simu_ML

# Comparison with not-MIWAE: Supplement Figure S16
$PY code/figures/notmiwae_figure.py $RES/notmiwae_study4 $FIG/simu_notMIWAE

# Direct covariate effects: Supplement Figures S17 and S18
$PY code/simu_revision/direct_covariate/summarize_simu_cov.py --res-root $RES/direct_covariate --out $FIG/simu_direct_covariate

# ESS, sensitivity to the number of substantive factors: Supplement Figure S23
$PY code/figures/k1_sensitivity_figure.py

echo "figures are in $FIG"
