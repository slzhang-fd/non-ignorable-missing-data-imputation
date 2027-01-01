#!/bin/bash
#SBATCH --job-name=ess_postprocess
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=00:15:00
#SBATCH --output=log_%A_%a.out
#SBATCH --error=log_%A_%a.err
# Slurm array version of postprocess.py. Set REPRO, RAW, OUT, PY and PARTS (number of array tasks).
set -euo pipefail
umask 077
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "$PY" -u postprocess.py --root "$REPRO" --raw "$RAW" --out "$OUT" --part "${SLURM_ARRAY_TASK_ID:-0}" --parts "${PARTS:-1}" "$@"
