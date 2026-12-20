# jax_race

A single-car, full-lap PPO and LoRA pilot for F1TENTH Gym JAX. It is independent of the TorchRL experiment tree. It tests which parameters should learn at each stage. The tiny smoke runs establish implementation behavior only.

## First run

Use Python 3.12, uv and Git with GitHub access. Run from this directory. With the supplied private ZIP, the converted training and validation maps are already in the ignored data directory. After a Git-only checkout, follow the map instructions below first.

```bash
uv sync --python 3.12 --extra test
source .venv/bin/activate
python -m pytest -q
python pilot.py
```

For a compatible NVIDIA driver on Linux, add `--extra gpu` to the sync command for CUDA 12. Verify the backend with `python -c 'import jax; print(jax.devices())'` before a large run. The simulator and jax_pf use the revisions in pyproject.toml. Like the simulator's uv project, this project overrides jax_pf's older JAX bound. Use uv to resolve the Git dependencies. First compilation on each map can dominate a pilot.

The pilot trains on pilot_3C_38, tests stage transfers, then evaluates the emergent checkpoint on round4_048. It uses eight environments, one update per stage, 13 ticks per episode and K=5 to exercise partial intervals. It checks the exact sets of updated parameter groups. Pass a fresh `--out` directory each time. Checkpoints hold model weights and metadata, with fresh optimizers at stage changes. They are not resumable optimizer snapshots.

## Maps

The supplied examples derive from the user's marl_race commit edbbc898d8ad6fc06a2eea3839f99cf86d21e52e, under maps/skills. Retain the source dataset's access restrictions. To regenerate in a clean checkout with a sibling marl_race directory, run

```bash
python -m jax_race.maps ../marl_race/maps/skills pilot_3C_38 round4_048
```

Use any IDs from behavioral_sections.json. The converter reads x and y, estimates left and right widths by tracing normals at quarter-pixel increments, and saves maps prefixed with jr_. It keeps training and held-out splits separate. The pilot maps were chosen to include all five behaviors. Choose a label-independent map split for a formal emergence study. Existing output directories are protected. Use maps with zero raster rotation for the upstream collision routine. Each invocation uses one track. A second map causes a new compilation, so the simulator clears the upstream Chex trace counter between constructions.

## Experiment graph

| Stage | Required source | Driver | Router |
|---|---|---|---|
| flat | none | update backbone | base only |
| guided | flat | update LoRA | fixed section labels |
| selector | guided | frozen deterministic | learn |
| adapt | guided | update LoRA | learn |
| joint | guided | update backbone and LoRA | learn |
| emergent | flat | update backbone and LoRA | learn |

The last three guided descendants are alternative branches. Only guided training reads the section file. Emergent starts from the flat policy with zero residuals and no supervised adapter history. Six actions give every learned router the same base bypass and five rank-4 adapters. For emergent runs their IDs are anonymous. Guided action IDs 1–5 mean acceleration, braking, sustained, tight and reversal. The selector samples once every five ticks. At unlabeled starts guided uses the base, with overlaps resolved in descending priority R,T,S,B,A. Lookup bins are approximately 5 cm. Sections may wrap around the lap. No auxiliary diversity reward is applied.

## Example with longer episodes

```bash
python -m jax_race.run flat jr_pilot_3C_38 --envs 16 --macros 32 --updates 5 --out runs/base
python -m jax_race.run guided jr_pilot_3C_38 --envs 16 --macros 32 --updates 5 --source runs/base --out runs/bank
for mode in selector adapt joint; do
    python -m jax_race.run "$mode" jr_pilot_3C_38 --envs 16 --macros 32 --updates 5 --source runs/bank --out "runs/$mode"
done
python -m jax_race.run emergent jr_pilot_3C_38 --envs 16 --macros 32 --updates 10 --source runs/base --out runs/emergent
python -m jax_race.run eval jr_round4_048 --source runs/emergent --seed 10042 --out runs/eval
```

These are functional examples, not a tuned training schedule. Actual decisions exclude padding. The maximum per update is envs × macros × 5. With 192 environments and 64 macros, 30/44/26 updates give nominal V4-style backbone/bank/selector budgets, or use 30/70 for flat plus emergent. For a flat control use 100 updates. Report actual cumulative_decisions from run.json. Exact V4 budget enforcement and early stopping are outside this pilot.

For a matched evaluation repeat `eval` with the same seed, map, envs and horizon and a new output directory. Omit --route for the native policy or choose --route base, random, labels, learned or 1 through 5. The labels option uses privileged information. evaluation.json includes the first episode per slot, completion, contact, time and a behavior_by_route count matrix. Rows identify current track context (unlabeled,A,B,S,T,R), columns identify executed route (base,1–5). Rows are measured each tick. Evaluate fixed options to distinguish routing from ability. This is passive full-lap analysis, not matched section resets.

## Implementation choices

* Stock ST, RK4 with five 10 ms substeps, speed limits 0–8 m/s, stock collision and 64-beam LiDAR, progress+time+alive reward. The winding reference is placed inside the polygon away from the road to handle straight starts. No V4 MF6.1 or swept contacts.
* 70 inputs, fixed scaling, absolute arclength removed. Two tanh hidden layers of width 128. Gaussian driver with fixed latent standard deviation 0.45 and tanh applied before scaling steering rate and acceleration. PPO ratios use the latent samples, so the common transformation cancels.
* Functional JAX models, Flax serialization, Optax updates. Two clipped PPO objectives use the same snapshot. Low-level GAE spans switches. Macro rewards and discounts use actual duration. The time limit is a finite-horizon terminal. Invalid padding is excluded from losses. Selector entropy coefficient 0.01, gamma 0.9995, lambda 0.99.
* Add parameter-freezing or initialization variants in jax_race/policy.py. For other algorithms reuse env.batched and implement the relevant learner. Current scope excludes skrl, SAC, MAPPO, W&B, Slurm launchers and controlled V4 section replay.

## Phase 1A on Wahab

Train flat PPO on `jr_pilot_3C_38`. From the repo root with the converted map present, run

```bash
uv sync --python 3.12 --extra gpu --extra test --extra phase1a
source .venv/bin/activate
mkdir -p logs runs
wandb login
export WANDB_MODE=online WANDB_PROJECT=jax-race-phase1a
JOB=$(sbatch --parsable scripts/hpc/phase1a.sbatch)
echo "$JOB"
squeue -j "$JOB"
```

Tasks 0–4 use seed 42, 5–9 use 43 and 10–14 use 44. Each block runs A through E in order with (envs, macros) of (256,48), (512,24), (1024,12), (2048,6) and (4096,3). The array permits three concurrent single-GPU tasks. Use `sbatch --array=0 scripts/hpc/phase1a.sbatch --smoke` for a short connectivity check. Set WANDB_MODE to offline or disabled before submission if needed. W&B uses the array directory name as its group. The shared private compilation cache lives under ~/.cache/jax_race/phase1a.

Each full run performs 200 updates × 61,440 nominal driving decisions with 3 epochs × 48 minibatches per update. Masked padding is excluded from the actual decisions column. Under runs/phase1a_JOBID/A_42/ and its peers, checkpoints/{1843200,6144000,12288000} hold transferable weights and metadata at updates 30, 100 and 200. These are nominal budgets. Evaluation decisions are excluded.

Evaluation uses 64 fixed randomized starts (seed 10042) on the training map with deterministic actions at updates 0, 5 and every tenth update. W&B tracks clean completion, normalized signed progress from reset, collision rate and mean successful lap seconds when defined. Local evaluation.csv also records timeouts and median lap time. Training time includes training compilation and excludes evaluation and checkpoint writes. Stable D95 is the first of three consecutive evaluations with at least 95% clean completion. Unreached thresholds remain null.

Run `python analyze.py "runs/phase1a_${JOB}"` for results.csv, convergence.png and efficiency.png from completed runs. Curves show individual seeds, means and one standard deviation. Lap times use only seeds with successful laps. The vertical line marks the halfway checkpoint.

## Phase 1A zero-shot validation

Use the original Phase 1A output directory containing weights.msgpack for all 45 snapshots. From the repo root with the Phase 1A environment active, set SOURCE to that directory. The preparation command verifies checksums and converts missing tracks from the sibling marl_race checkout. Pass --skills to override the source map directory.

```bash
SOURCE=runs/phase1a_8403846
mkdir -p logs
python -m jax_race.zero_shot prepare "$SOURCE" &&
    ZERO=$(sbatch --parsable scripts/hpc/zero_shot.sbatch "$SOURCE")
echo "$ZERO"
```

The six array tasks run practice_speed_01, practice_braking_01, practice_sweeper_03, practice_hairpin_05, chicane_04 and round4_048 in that order. Each task reuses one evaluator across the frozen flat policies with 64 paired resets, evaluation seed 10042 and a 4,000-decision limit. No training or W&B connection is required. Output goes to a fresh directory per array job.

After all six tasks finish, run

```bash
python -m jax_race.zero_shot summarize "$SOURCE" --out "runs/zero_shot_${ZERO}"
```

The command verifies the complete matrix before producing results.csv (270 rows), by_track.csv (90), by_checkpoint.csv (45) and summary.csv (15). Rates and progress weight each track equally. Completion variability is the sample standard deviation across three training seeds. Successful lap times are pooled by successful episode within a track and omitted from cross-track averages. Use this selection split for development and keep the test split untouched.

## Phase 1B.1 multi-track scaling

This benchmark uses the 16 training circuits in `configs/tracks_v1.json`. With the Phase 1A environment active and a sibling marl_race checkout, run from the repository root on Wahab

```bash
mkdir -p logs runs
python -m jax_race.phase1b prepare --skills "$HOME/marl_race/maps/skills" &&
    JOB=$(sbatch --parsable scripts/hpc/phase1b.sbatch)
echo "$JOB"
squeue -j "$JOB"
```

Preparation checks training split and source geometry fingerprints against the manifest, converts missing maps, and checks local metadata, raster orientation and file presence. To exercise the runner first, submit `sbatch --array=0 scripts/hpc/phase1b.sbatch --smoke` for a small two-track job.

| Case | Active maps | Environments per active map |
| --- | ---: | ---: |
| M1 | 1 | 2048 |
| M2 | 2 | 1024 |
| M3 | 4 | 512 |
| M4 | 8 | 256 |
| M5 | 16 | 128 |

Each array task uses one GPU, one flat PPO policy and one optimizer. Groups hold independent state on every track, including inactive tracks. Each shuffled cycle visits all 16 once. Active collectors run vectorized environments on the same policy snapshot and compute advantages independently. JAX dispatches the separate map collectors before a shared synchronization point. Concurrent GPU kernel execution is not guaranteed. The merged batch uses six macros of five driving ticks per environment, three epochs and 48 minibatches. No behavioral labels enter the policy.

Seed 42 is fixed. After 32 warm-up updates, 96 measured updates allocate 368,640 nominal decisions per map. The benchmark discards weights. Run the following after all five tasks succeed.

```bash
python -m jax_race.phase1b summarize --root "runs/phase1b_${JOB}"
```

The combined summary.csv reports valid decisions per second, synchronized collection (including merge) and PPO seconds, and sampled steady GPU utilization and peak memory. Missing GPU telemetry is blank. Setup and warm-up wall times include the backend compilation events reported in backend_compile_s. Do not add these overlapping measurements. Check steady_compile_s for recompilation. Cache reuse can affect startup. Each case also records config.json, updates.csv, tracks.json, gpu.csv and summary.json. The GPU samples are timestamp, GPU utilization percent, memory used in MiB and power in watts.
