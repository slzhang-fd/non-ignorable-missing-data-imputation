#!/bin/bash
#SBATCH --job-name=cfg_sweep
#SBATCH --output=logs/output_%A_%a.log
#SBATCH --error=logs/error_%A_%a.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=365-00:00:00
#SBATCH --mem=2900M

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

# Total feasible (country, config) pairs across 29 ESS countries and
# the 21-config grid (1,1) ... (11,2), filtered to Bentler ratio >= 5:
#     365 tasks
#
# Submit from real_data/per_country_selection/ :
#     sbatch --array=0-364 run_extension.sh
${PYTHON:-python3.11} -u fit_extension.py $SLURM_ARRAY_TASK_ID
