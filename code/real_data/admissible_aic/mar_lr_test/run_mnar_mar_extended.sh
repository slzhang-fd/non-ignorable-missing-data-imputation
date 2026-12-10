#!/bin/bash
#SBATCH --job-name=mnar_mar_ext
#SBATCH --output=logs/output_%A_%a.log
#SBATCH --error=logs/error_%A_%a.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=365-00:00:00
#SBATCH --mem=6G

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

# 11 still-non-rejected countries x 5 reps = 55 tasks.
# Longer Adam (15000), no MySA_Ruppert, longer IS MC (M_burn=1000, M_gibbs=2000,
# M_is=10000). Used to rule out residual MC/local-opt noise for the 11
# countries that still didn't reject MAR after the multi-start round.
#
# Submit from real_data/admissible_aic/mar_lr_test/ :
#     sbatch --array=0-54 run_mnar_mar_extended.sh
${PYTHON:-python3.11} -u mnar_mar_fit_extended.py $SLURM_ARRAY_TASK_ID
