#!/bin/bash
#SBATCH --job-name=mnar_mar_multi
#SBATCH --output=logs/output_%A_%a.log
#SBATCH --error=logs/error_%A_%a.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=365-00:00:00
#SBATCH --mem=6G

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

# 14 non-rejected countries x 5 multi-start reps = 70 tasks.
# Each task: paired MAR + MNAR fit with a different init seed; aggregator
# (compute_lr_test.py) takes the best ll across the 5 reps per side per country
# to obtain the proper MLEs.
#
# Submit from real_data/admissible_aic/mar_lr_test/ :
#     sbatch --array=0-69 run_mnar_mar_multi.sh
${PYTHON:-python3.11} -u mnar_mar_fit_multi.py $SLURM_ARRAY_TASK_ID
