#!/bin/bash
#SBATCH --job-name=study2_1
#SBATCH --output=res/output_%A_%a.log
#SBATCH --error=res/error_%A_%a.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=365-00:00:00
#SBATCH --mem=30G

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

# One array task = one simulation replicate (seed = task id). Run setup_dirs.sh first.
#     sbatch --array=1-100 run_study2_1.sh
${PYTHON:-python3.11} -u simu2_1.py $SLURM_ARRAY_TASK_ID
