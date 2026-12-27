#!/bin/bash
#SBATCH --job-name=simu2ml_gen
#SBATCH --output=res2_ml/logs/gen_%A_%a.log
#SBATCH --error=res2_ml/logs/gen_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=365-00:00:00
#SBATCH --mem=2900M

# Comparison with missForest and RF-MICE, data generation: one array task = one replicate (seed = task id).
#     sbatch --array=1-100 run_simu2_gen.sh

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

mkdir -p res2_ml/logs

${PYTHON:-python3.11} -u simu2_gen.py
