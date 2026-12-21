#!/bin/bash
#SBATCH --job-name=jax-sections
#SBATCH --partition=reserved-q1wang
#SBATCH --account=q1wang
#SBATCH --qos=q1wang
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-task=1
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="$HOME/.cache/jax_race/sections"
mkdir -p "$JAX_COMPILATION_CACHE_DIR"
commit=$(git rev-parse HEAD)
[[ ${JAX_RACE_COMMIT:-$commit} == "$commit" ]] || { echo "Checkout changed after submission" >&2; exit 1; }
export JAX_RACE_COMMIT="$commit"
source_dir=${1:-../marl_race}
[[ -s "$source_dir/maps/skills/behavioral_sections.json" ]] || { echo "Expected marl_race checkout at $source_dir" >&2; exit 1; }
echo "Testing $commit with maps from $source_dir"
JAX_PLATFORMS=cpu python -m pytest -q tests/test_behavior_data.py tests/test_section_scoring.py tests/test_sections.py
exec python -m jax_race.section_smoke --require-gpu --source "$source_dir" \
    --seed 42 --out "runs/sections_$SLURM_JOB_ID"
