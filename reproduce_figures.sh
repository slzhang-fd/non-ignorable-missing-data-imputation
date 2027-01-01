#!/bin/bash
# Redraws the simulation figures of the paper and rebuilds the tables and figures of the ESS analysis from the
# small result files in output/. Needs no cluster and takes a few minutes on a laptop.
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

# ESS analysis with calibrated cutpoints, from output/ess/calibrated_cutpoints/calib_long.csv and calib_extra.csv
ESS=code/real_data
$PY $ESS/calibrated_cutpoints/table2_panelA.py > /dev/null        # Table 2, Panel A
$PY $ESS/calibrated_cutpoints/make_tables.py                      # Table 2 Panel B, Table S8, companion files, figure inputs
$PY $ESS/calibrated_cutpoints/make_figures.py                     # Figures 5, 6, S20 and S21
$PY code/figures/k1_sensitivity_figure.py                         # Figure S23: sensitivity to the number of substantive factors
$PY $ESS/sensitivity_kappa/table_S12.py > /dev/null               # Table S12 and the numbers of Supplement D.10
$PY $ESS/descriptives/covariates_by_income_response.py > /dev/null   # Table S7
$PY $ESS/chain_diagnostics/metrics.py > /dev/null                 # Table S9
$PY $ESS/chain_diagnostics/trace_coordinates.py                   # Figure S24
$PY $ESS/additional_checks/two_item_mar.py > /dev/null            # two-item analysis of Supplement D.4
$PY $ESS/calibrated_cutpoints/text_numbers.py > output/ess/calibrated_cutpoints/text_numbers.txt   # numbers quoted in the text

echo "figures are in $FIG"
