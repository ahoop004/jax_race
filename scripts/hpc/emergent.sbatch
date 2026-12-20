#!/bin/bash
#SBATCH --job-name=jax-em
#SBATCH --partition=reserved-q1wang
#SBATCH --account=q1wang
#SBATCH --qos=q1wang
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-task=1
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="$HOME/.cache/jax_race/emergent"
mkdir -p "$JAX_COMPILATION_CACHE_DIR"
[[ "$(git rev-parse HEAD)" == "$JAX_RACE_COMMIT" ]] || { echo "Checkout changed after submission" >&2; exit 1; }
python -c 'import jax; print(jax.devices()); assert jax.default_backend()=="gpu" and jax.device_count()==1'
python -m jax_race.emergent "$@" --task "$SLURM_ARRAY_TASK_ID"
