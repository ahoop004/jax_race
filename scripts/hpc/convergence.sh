#!/bin/bash
# Submit from the jax_race checkout. Resume only a stopped study in this checkout.
set -euo pipefail
umask 077
fail() { echo "$*" >&2; exit 1; }

if [[ ${1:-} == --worker ]]; then
    cd "$SLURM_SUBMIT_DIR"
    [[ $(git rev-parse HEAD) == "$JAX_RACE_COMMIT" ]] || fail "Checkout changed since submission"
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
    op=$2
    shift 2
    case "$op" in
        prepare|assemble|report)
            export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
            if [[ $op == prepare ]]; then
                .venv/bin/python -m pytest -q tests/test_study*.py tests/test_manager_ppo.py tests/test_section_plan.py
            fi ;;
        flat|probe|specialist|selector|controls)
            export XLA_PYTHON_CLIENT_PREALLOCATE=false
            export JAX_COMPILATION_CACHE_DIR="$HOME/.cache/jax_race/convergence"
            mkdir -p "$JAX_COMPILATION_CACHE_DIR"
            .venv/bin/python -c 'import jax; print(jax.devices()); assert jax.default_backend()=="gpu" and jax.device_count()==1'
            if [[ $op == specialist ]]; then set -- "$@" --route "$SLURM_ARRAY_TASK_ID"; fi ;;
        *) fail "Unexpected worker operation" ;;
    esac
    exec .venv/bin/python -m jax_race.study "$op" "$@"
fi

usage="Usage: bash scripts/hpc/convergence.sh --smoke|--full [marl_race_dir] OR --resume RUN_DIR"
[[ -x .venv/bin/python ]] || fail "Expected .venv under the jax_race checkout"
JAX_RACE_COMMIT=$(git rev-parse HEAD)
export JAX_RACE_COMMIT
case ${1:-} in
    --smoke|--full)
        [[ $# -le 2 ]] || fail "$usage"
        mode=${1#--}
        source_dir=$(realpath "${2:-../marl_race}")
        [[ -s "$source_dir/maps/skills/behavioral_sections.json" ]] || fail "Missing marl_race maps under $source_dir"
        mkdir -p runs
        root=$(mktemp -d "$PWD/runs/convergence_${mode}_s42_XXXXXXXX")
        printf '%s\n' "$JAX_RACE_COMMIT" "$mode" "$source_dir" "$PWD" > "$root/launcher.txt"
        : > "$root/jobs.txt" ;;
    --resume)
        [[ $# == 2 ]] || fail "$usage"
        root=$(realpath -e "$2")
        [[ -s $root/launcher.txt && -f $root/jobs.txt && -O $root ]] || fail "Missing or unowned study directory"
        mapfile -t run < "$root/launcher.txt"
        [[ ${#run[@]} == 4 && ${run[0]} == "$JAX_RACE_COMMIT" && ${run[3]} == "$PWD" ]] || fail "Resume from the original checkout and commit"
        mode=${run[1]}
        source_dir=${run[2]}
        [[ $mode =~ ^(smoke|full)$ && ${root##*/} == convergence_${mode}_s42_* ]] || fail "Study mode mismatch"
        [[ -s "$source_dir/maps/skills/behavioral_sections.json" ]] || fail "Missing original marl_race maps" ;;
    *) fail "$usage" ;;
esac

exec 9>>"$root/jobs.txt"
flock -n 9 || fail "Another submission is in progress"
if [[ $1 == --resume ]]; then
    # %i can be a single job ID, an array element, or a compressed array range.
    live=$(squeue -h -u "$(id -un)" -o '%i') || fail "Could not check Slurm job state"
    while read -r name id; do
        [[ $id =~ ^[0-9]+$ ]] || fail "Invalid jobs.txt"
        if grep -Eq "^[[:space:]]*$id(_|[[:space:]]*$)" <<< "$live"; then fail "Study job $name $id still active"; fi
    done < "$root/jobs.txt"
    # Inconsistent markers could let downstream jobs bypass new dependencies.
    check_parents() {
        local op=$1 parent
        shift
        [[ -f "$root/$op.done" ]] || return 0
        for parent in "$@"; do
            [[ -f "$root/$parent.done" ]] || fail "Missing $parent.done for completed $op"
        done
    }
    check_parents flat prepare
    check_parents probe flat
    for op in L{1..5}; do check_parents "$op" probe; done
    check_parents assemble L{1..5}
    check_parents selector assemble
    check_parents controls assemble
    check_parents report selector controls
fi

echo "Results in $root"
duration=1-12:00:00
extra=()
if [[ $mode == smoke ]]; then duration=01:00:00; extra=(--smoke); fi
common=(--parsable --export=ALL --partition=reserved-q1wang --account=q1wang --qos=q1wang --nodes=1 --ntasks=1 --cpus-per-task=4)
declare -A jobs
submit_stage() {
    local op=$1 file="%x-%j" job parent deps="" routes="" i
    shift
    jobs[$op]=""
    local resources=(--gpus-per-task=1 --time="$duration") args=()
    if [[ $op == specialist ]]; then
        for i in {1..5}; do
            if [[ ! -f "$root/L$i.done" ]]; then routes+="${routes:+,}$i"; fi
        done
        [[ -n $routes ]] || return 0
        if [[ $routes == 1,2,3,4,5 ]]; then routes=1-5; fi
        resources+=(--array="$routes%3")
        file="%x-%A_%a"
    elif [[ -f "$root/$op.done" ]]; then
        return 0
    fi
    case "$op" in
        prepare|assemble|report) resources=(--time=01:00:00) ;;
    esac
    if [[ $op == prepare ]]; then args=(--source "$source_dir" "${extra[@]}"); fi
    for parent in "$@"; do
        if [[ -n ${jobs[$parent]} ]]; then deps+=":${jobs[$parent]}"; fi
    done
    if [[ -n $deps ]]; then resources+=(--dependency="afterok$deps" --kill-on-invalid-dep=yes); fi
    job=$(sbatch "${common[@]}" -J "jax-cv-$op" "${resources[@]}" \
        --output="$root/$file.out" --error="$root/$file.err" \
        scripts/hpc/convergence.sh --worker "$op" --root "$root" "${args[@]}")
    job=${job%%;*}
    [[ $job =~ ^[0-9]+$ ]] || fail "Unexpected sbatch response: $job"
    jobs[$op]=$job
    echo "$op $job" >&9
    echo "$op $job"
}

submit_stage prepare
submit_stage flat prepare
submit_stage probe flat
submit_stage specialist probe
submit_stage assemble specialist
submit_stage selector assemble
submit_stage controls assemble
submit_stage report selector controls
echo "Results in $root"
