#!/bin/bash
#SBATCH --job-name=simu2ml_pnig
#SBATCH --output=res2_ml/logs/pnig_%A_%a.log
#SBATCH --error=res2_ml/logs/pnig_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=365-00:00:00
#SBATCH --mem=2900M

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

mkdir -p res2_ml/logs

${PYTHON:-python3.11} -u simu2_prop_nonign.py
