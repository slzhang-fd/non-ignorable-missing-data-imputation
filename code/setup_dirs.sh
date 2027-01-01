#!/bin/bash
# Create the output folders that the scripts and the Slurm log paths expect.
# Run once from the code/ folder:  bash setup_dirs.sh
set -e
cd "$(dirname "$0")"
mkdir -p res_folder/simu_ignorable \
  "res_folder/ignorable figures/simu1_1_figures/redo3" \
  "res_folder/ignorable figures/simu2_1_figures/redo2" \
  "res_folder/ignorable figures/simu2_2_figures/redo2" \
  "res_folder/ignorable figures/simu2_3_figures/redo2" \
  res_folder/simu3_res/simu31-redo2 res_folder/simu3_res/simu32-redo2 \
  simu2/res simu2/res22 simu2/res3 simu3/res3 simu3/res4 \
  simu4_20/data4 simu4_20/res simu4_20/figures \
  simu_revision/study2_ml/res2_ml/logs simu_revision/direct_covariate/res_cov/logs \
  simu_revision/notmiwae_study4/res simu_revision/notmiwae_study4/logs \
  real_data/per_country_selection/fits_extension real_data/per_country_selection/logs real_data/per_country_selection/results_extension \
  real_data/admissible_aic/res real_data/admissible_aic/logs real_data/admissible_aic/figures_admissible \
  real_data/admissible_aic/mar_lr_test/paired_fits real_data/admissible_aic/mar_lr_test/paired_fits_multi \
  real_data/admissible_aic/mar_lr_test/paired_fits_extended real_data/admissible_aic/mar_lr_test/logs \
  real_data/sensitivity_kappa/logs

# The ESS scripts read the two analysis files from real_data/.
cp ../data/ess/response_xcov_data.csv ../data/ess/post_weights.csv real_data/
echo "output folders created, ESS analysis files copied to real_data/"
