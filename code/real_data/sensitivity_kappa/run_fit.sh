#!/bin/bash
#SBATCH --job-name=kappa_fixed
#SBATCH --output=logs/%x_%A_%a.log
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=365-00:00:00
#SBATCH --mem=6G

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

# Fits with kappa held fixed (Supplement D.10): 3 values x 29 countries x 5 fits = 435 tasks. The array task id
# is the country index (0 to 28); the arguments are the mode (zero, double, times5) and the fit number (0 to 4).
#
# Submit from real_data/sensitivity_kappa/ :
#     mkdir -p logs
#     for mode in zero double times5; do for rep in 0 1 2 3 4; do sbatch --array=0-28 run_fit.sh $mode $rep; done; done
${PYTHON:-python3.11} -u fit_fixed_kappa.py $1 $SLURM_ARRAY_TASK_ID $2
