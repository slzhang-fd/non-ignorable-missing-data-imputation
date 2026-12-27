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

# Final fits of the application: 29 countries x 5 fits = 145 tasks. The array task id is the
# country index (0 to 28) and the first argument is the fit number (0 to 4).
#
# Submit from real_data/admissible_aic/ :
#     for rep in 0 1 2 3 4; do sbatch --array=0-28 run_admissible.sh $rep; done
REP_IDX=${1:-0}
${PYTHON:-python3.11} -u real_analysis_admissible.py $SLURM_ARRAY_TASK_ID $REP_IDX
