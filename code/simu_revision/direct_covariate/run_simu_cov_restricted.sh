#!/bin/bash
#SBATCH --job-name=simucov_rest
#SBATCH --output=res_cov/logs/restricted_%A_%a.log
#SBATCH --error=res_cov/logs/restricted_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=365-00:00:00
#SBATCH --mem=2900M

# Direct-covariate study, restricted model: one array task = one replicate (seed = task id). Needs the data written by run_simu_cov_gen.sh.
#     DIRECT_STRENGTH=0.3 sbatch --array=1-100 run_simu_cov_restricted.sh

cd "${SLURM_SUBMIT_DIR:-$PWD}"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export DIRECT_STRENGTH="${DIRECT_STRENGTH:-0.3}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/.matplotlib}"

mkdir -p res_cov/logs "$MPLCONFIGDIR"

${PYTHON:-python3.11} -u simu_cov_restricted.py
