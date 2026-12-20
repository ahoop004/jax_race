#!/bin/bash
#SBATCH --job-name=jax-zero
#SBATCH --partition=reserved-q1wang
#SBATCH --account=q1wang
#SBATCH --qos=q1wang
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-task=1
#SBATCH --time=02:00:00
#SBATCH --array=0-5%3
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="$HOME/.cache/jax_race/zero_shot"
mkdir -p "$JAX_COMPILATION_CACHE_DIR"
export JAX_RACE_COMMIT="$(git rev-parse HEAD)"
echo "$(hostname) $JAX_RACE_COMMIT task=$SLURM_ARRAY_TASK_ID"
python -c 'import jax; print(jax.devices()); assert jax.default_backend() == "gpu"'
python -m jax_race.zero_shot evaluate "${1:?Phase 1A root required}" \
    --task "$SLURM_ARRAY_TASK_ID" --out "runs/zero_shot_$SLURM_ARRAY_JOB_ID"
