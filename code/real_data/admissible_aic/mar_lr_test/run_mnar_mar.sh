#!/bin/bash
#SBATCH --job-name=mnar_mar
#SBATCH --output=logs/output_%A_%a.log
#SBATCH --error=logs/error_%A_%a.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=365-00:00:00
#SBATCH --mem=6G

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

# 29 countries -- one paired MAR + MNAR fit each at AIC-min-among-admissible
# (K1, K2). Same recipe both sides: Adam 6000 + MySA_Ruppert 3000, lr=0.01.
# Same initial values used for both fits.
#
# Submit from real_data/admissible_aic/mar_lr_test/ :
#     sbatch --array=0-28 run_mnar_mar.sh
${PYTHON:-python3.11} -u mnar_mar_fit.py $SLURM_ARRAY_TASK_ID
