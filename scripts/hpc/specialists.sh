#!/bin/bash
# Run from the jax_race checkout root. Each array task trains one adapter.
set -euo pipefail
umask 077
if [[ ${1:-} == --worker ]]; then
    cd "$SLURM_SUBMIT_DIR"
    [[ $(git rev-parse HEAD) == "$JAX_RACE_COMMIT" ]] || { echo "Checkout changed since submission" >&2; exit 1; }
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
    op=$2
    shift 2
    case "$op" in
        prepare|assemble)
            export JAX_PLATFORMS=cpu
            if [[ $op == prepare ]]; then
                .venv/bin/python -m pytest -q tests/test_preview.py tests/test_specialist_ppo.py tests/test_specialists.py
            fi ;;
        backbone|train)
            export XLA_PYTHON_CLIENT_PREALLOCATE=false
            export JAX_COMPILATION_CACHE_DIR="$HOME/.cache/jax_race/specialists"
            mkdir -p "$JAX_COMPILATION_CACHE_DIR"
            .venv/bin/python -c 'import jax; print(jax.devices()); assert jax.default_backend()=="gpu" and jax.device_count()==1'
            if [[ $op == train ]]; then set -- "$@" --route "$SLURM_ARRAY_TASK_ID"; fi ;;
        *) exit 2 ;;
    esac
    exec .venv/bin/python -m jax_race.specialists "$op" "$@"
fi

if [[ $# -gt 2 || ! ${1:-} =~ ^--(smoke|full)$ ]]; then
    echo "Usage: bash scripts/hpc/specialists.sh --smoke|--full [marl_race_dir]" >&2
    exit 2
fi
seed=${SEED:-42}
backbone=${BACKBONE:-P1}
[[ $backbone =~ ^P[01]$ ]] || { echo "Expected BACKBONE=P0 or P1" >&2; exit 2; }
[[ $seed =~ ^[0-9]+$ ]] || { echo "Invalid SEED" >&2; exit 2; }
source_dir=$(realpath "${2:-../marl_race}")
[[ -s "$source_dir/maps/skills/behavioral_sections.json" ]] || { echo "Missing marl_race maps under $source_dir" >&2; exit 2; }
[[ -x .venv/bin/python ]] || { echo "Expected .venv under the jax_race checkout" >&2; exit 2; }
JAX_RACE_COMMIT=$(git rev-parse HEAD)
export JAX_RACE_COMMIT
mkdir -p runs
root=$(mktemp -d "$PWD/runs/specialists_${1#--}_${backbone}_s${seed}_XXXXXXXX")
echo "Results in $root"
extra=()
hours=12
if [[ $1 == --smoke ]]; then extra=(--smoke); hours=1; fi
common=(--parsable --export=ALL --partition=reserved-q1wang --account=q1wang --qos=q1wang --nodes=1 --ntasks=1 --cpus-per-task=4)
gpu=(--gpus-per-task=1 --time="$hours:00:00")
dep=()
submit_stage() {
    local op=$1 file="%x-%j" job
    shift
    local args=()
    if [[ $op == train ]]; then file="%x-%A_%a"; fi
    if [[ $op == prepare ]]; then args=(--source "$source_dir" --seed "$seed" --backbone "$backbone" "${extra[@]}"); fi
    job=$(sbatch "${common[@]}" "${dep[@]}" -J "jax-j4-$op" "$@" \
        --output="$root/$file.out" --error="$root/$file.err" \
        scripts/hpc/specialists.sh --worker "$op" --root "$root" "${args[@]}")
    job=${job%%;*}
    [[ $job =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch response: $job" >&2; exit 1; }
    echo "$op $job" | tee -a "$root/jobs.txt"
    dep=(--dependency="afterok:$job" --kill-on-invalid-dep=yes)
}
submit_stage prepare --time=00:30:00
submit_stage backbone "${gpu[@]}"
submit_stage train "${gpu[@]}" --array=1-5%3
submit_stage assemble --time=00:15:00
echo "Results in $root"
