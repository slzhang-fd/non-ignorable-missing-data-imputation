#!/bin/bash
#SBATCH --job-name=m1_mask10
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%A_%a.log
#SBATCH --error=logs/%A_%a.err
set -euo pipefail
umask 077
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
: "${REPRO:?Set REPRO to the R2 reproducibility_materials directory}"
: "${PY:?Set PY to the Python executable in the survey environment}"
exec "$PY" -u masked_fit.py "$SLURM_ARRAY_TASK_ID" "$@"
