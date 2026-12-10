#!/bin/bash
#SBATCH --job-name=study2_2
#SBATCH --output=res22/output_%A_%a.log
#SBATCH --error=res22/error_%A_%a.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=365-00:00:00
#SBATCH --mem=30G

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

# One array task = one simulation replicate (seed = task id). Run setup_dirs.sh first.
#     sbatch --array=1-100 run_study2_2.sh
${PYTHON:-python3.11} -u simu2_2.py $SLURM_ARRAY_TASK_ID
