#!/bin/bash
# Validation against the paper: white wine experiment, 4 missingness models x 5 seeds.
#   mkdir -p logs wine_res
#   sbatch --array=1-20 run_wine.sh
#SBATCH --job-name=notmiwae_wine
#SBATCH --output=logs/wine_%A_%a.log
#SBATCH --error=logs/wine_%A_%a.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=0-08:00:00
#SBATCH --mem=6G

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
MASKS=(none linear selfmasking selfmasking_known)
I=$((SLURM_ARRAY_TASK_ID - 1))
MASK=${MASKS[$((I / 5))]}
SEED=$((I % 5 + 1))
mkdir -p wine_res
${PYTHON:-python3.11} -u validate_wine.py ../../../data/wine/winequality-white.csv $MASK $SEED > wine_res/wine_${MASK}_${SEED}.json
