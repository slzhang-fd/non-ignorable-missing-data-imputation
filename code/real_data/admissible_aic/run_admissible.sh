#!/bin/bash
#SBATCH --job-name=adm_aic
#SBATCH --output=logs/output_%A_%a.log
#SBATCH --error=logs/error_%A_%a.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=365-00:00:00
#SBATCH --mem=6G

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

# 29 countries x 2 reps = 58 task slots.
# Match real_analysis_aic.py / run_poly_aic.sh convention: --array=0-28
# is the country index, REP_IDX is the second arg passed via sbatch.
#
# Submit from real_data/admissible_aic/ :
#     sbatch --array=0-28 run_admissible.sh 0     # rep 0 for all countries
#     sbatch --array=0-28 run_admissible.sh 1     # rep 1 for all countries
REP_IDX=${1:-0}
${PYTHON:-python3.11} -u real_analysis_admissible.py $SLURM_ARRAY_TASK_ID $REP_IDX
