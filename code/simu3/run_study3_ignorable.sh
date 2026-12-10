#!/bin/bash
#SBATCH --job-name=study3_ign
#SBATCH --output=res4/output_%A_%a.log
#SBATCH --error=res4/error_%A_%a.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=365-00:00:00
#SBATCH --mem=30G

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
# Number of factors K_1 in the fitted model: submit once with N_ETA=1 and once with N_ETA=4,
#     N_ETA=1 sbatch --array=1-100 run_study3_ignorable.sh ; N_ETA=4 sbatch --array=1-100 run_study3_ignorable.sh
export N_ETA="${N_ETA:-1}"
# One array task = one simulation replicate (seed = task id). Run setup_dirs.sh first.
#     sbatch --array=1-100 run_study3_ignorable.sh
${PYTHON:-python3.11} -u simu3_2.py $SLURM_ARRAY_TASK_ID
