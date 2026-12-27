#!/bin/bash
#SBATCH --job-name=simu4_1_20
#SBATCH --output=res/output_4_1_%A%a.log
#SBATCH --error=res/error_4_1_%A%a.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=365-00:00:00
#SBATCH --mem=3G

# Study IV-1, ignorable model: one array task = one replicate (seed = task id). Needs the data written by run4_gen.sh.
#     sbatch --array=1-100 run4_1.sh

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

${PYTHON:-python3.11} -u simu4_1.py $SLURM_ARRAY_TASK_ID
