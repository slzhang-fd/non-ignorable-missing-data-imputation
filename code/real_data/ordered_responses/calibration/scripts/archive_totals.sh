#!/bin/bash
#SBATCH --job-name=m1_orig_mean
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%A_%a.log
#SBATCH --error=logs/%A_%a.err
set -euo pipefail
umask 077
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "$PY" -u archive_totals.py "$SLURM_ARRAY_TASK_ID"
