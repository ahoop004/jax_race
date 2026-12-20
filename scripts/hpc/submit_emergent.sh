#!/bin/bash
# Submit from repository root. Training and evaluation use separate GPU arrays.
set -euo pipefail
umask 077
mkdir -p logs runs
export JAX_RACE_COMMIT="$(git rev-parse HEAD)"
seed=${SEED:-42}
active=${ACTIVE:-4}
args=()
eval_array=0-5%3
case "${1:-}" in
  --smoke) args=(--smoke); eval_array=0 ;;
  "") ;;
  *) echo "Usage: bash scripts/hpc/submit_emergent.sh [--smoke]" >&2; exit 2 ;;
esac
[[ "$seed" =~ ^[0-9]+$ && "$active" =~ ^(4|8|16)$ ]] || exit 2
root=$(mktemp -d "runs/emergent${1:-}_s${seed}_XXXXXXXX")
echo "Results in $root"
script=scripts/hpc/emergent.sbatch
train=$(sbatch --parsable --array=0-4%3 "$script" train --seed "$seed" --active "$active" --root "$root" "${args[@]}")
train=${train%%;*}
echo "Training $train"
evaluation=$(sbatch --parsable --dependency="afterok:$train" --kill-on-invalid-dep=yes --array="$eval_array" "$script" evaluate --root "$root" "${args[@]}")
evaluation=${evaluation%%;*}
echo "Evaluation $evaluation"
sbatch --parsable --partition=reserved-q1wang --qos=q1wang --account=q1wang --ntasks=1 --cpus-per-task=2 --time=00:15:00 --job-name=jax-em-summary --output=logs/%x-%j.out --dependency="afterok:$evaluation" --kill-on-invalid-dep=yes --wrap=".venv/bin/python -m jax_race.emergent summarize --root $root ${args[*]}"
