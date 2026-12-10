#!/bin/bash
#SBATCH --job-name=simu4_gen20
#SBATCH --output=data4/output_gen_%A%a.log
#SBATCH --error=data4/error_gen_%A%a.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=1-00:00:00
#SBATCH --mem=4G

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

${PYTHON:-python3.11} -u simu4_gen.py $SLURM_ARRAY_TASK_ID
