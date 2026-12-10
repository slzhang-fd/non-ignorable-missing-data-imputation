#!/bin/bash
# Study IV with not-MIWAE: one replicate per array task.
#   mkdir -p logs res
#   sbatch --array=1-100 --export=ALL,MASK=oracle run_s4.sh
#   sbatch --array=1-100 --export=ALL,MASK=wrong  run_s4.sh
#   sbatch --array=1-100 --export=ALL,MASK=none   run_s4.sh
#SBATCH --job-name=notmiwae_s4
#SBATCH --output=logs/s4_%x_%A_%a.log
#SBATCH --error=logs/s4_%x_%A_%a.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=0-08:00:00
#SBATCH --mem=6G

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export S4_OUT=res
export S4_DATA_DIR=../../simu4_20/data4

${PYTHON:-python3.11} -u run_s4.py $SLURM_ARRAY_TASK_ID $MASK
