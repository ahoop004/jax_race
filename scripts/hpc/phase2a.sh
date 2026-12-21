#!/bin/bash
# Run from the checkout root with the existing emergent run directory.
set -euo pipefail
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
if [[ ${1:-} == --worker ]]; then
    cd "$SLURM_SUBMIT_DIR"
    source .venv/bin/activate
    [[ $(git rev-parse HEAD) == "$JAX_RACE_COMMIT" ]] || { echo "Checkout changed" >&2; exit 1; }
    export XLA_PYTHON_CLIENT_PREALLOCATE=false
    export JAX_COMPILATION_CACHE_DIR="$HOME/.cache/jax_race/phase2a"
    mkdir -p "$JAX_COMPILATION_CACHE_DIR"
    python -c 'import jax; print(jax.devices()); assert jax.default_backend()=="gpu" and jax.device_count()==1'
    exec python -m jax_race.phase2a run "$2" --out "$3" --task "$SLURM_ARRAY_TASK_ID"
fi
[[ $# == 1 && -d "$1" ]] || { echo "Usage: bash scripts/hpc/phase2a.sh runs/emergent_s42_..." >&2; exit 2; }
source .venv/bin/activate
mkdir -p logs runs
export JAX_RACE_COMMIT="$(git rev-parse HEAD)"
source_dir=$(realpath "$1")
JAX_PLATFORMS=cpu python -m jax_race.phase2a check "$source_dir"
out=$(mktemp -d runs/phase2a_XXXXXXXX)
echo "Results in $out"
common=(--parsable --partition=reserved-q1wang --account=q1wang --qos=q1wang --nodes=1 --ntasks=1)
job=$(sbatch "${common[@]}" -J jax-2a --array=0-5%3 --cpus-per-task=4 --gpus-per-task=1 \
    --time=04:00:00 --output=logs/%x-%A_%a.out scripts/hpc/phase2a.sh --worker "$source_dir" "$out")
job=${job%%;*}
echo "Evaluation $job"
printf -v command 'JAX_PLATFORMS=cpu .venv/bin/python -m jax_race.phase2a summarize %q --out %q' "$source_dir" "$out"
summary=$(sbatch "${common[@]}" -J jax-2a-summary --dependency="afterok:$job" --kill-on-invalid-dep=yes \
    --cpus-per-task=2 --time=00:15:00 --output=logs/%x-%j.out --wrap="$command")
echo "Summary ${summary%%;*}"
