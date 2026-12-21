# jax_race

Single-car PPO, LoRA and behavioral section experiments for F1TENTH Gym JAX. It is independent of the TorchRL experiment tree. It tests which parameters should learn at each stage. The tiny smoke runs establish implementation behavior only.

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
* Add parameter-freezing or initialization variants in jax_race/policy.py. For other algorithms reuse env.batched and implement the relevant learner.

## J1 and J2 behavioral sections

Use the existing Python environment and a sibling `marl_race` checkout with the
V4 inventory. Source maps stay in that checkout. The section cache lives under
`data/behavior/`, separate from existing pilot maps. To test on Wahab from
the repository root, run

```bash
mkdir -p logs
export JAX_RACE_COMMIT=$(git rev-parse HEAD)
sbatch scripts/hpc/sections.sbatch ../marl_race
```

The job runs focused tests on CPU and one mixed batch on a single GPU. It
converts only `pilot_3C_38` from the training split. Logs go to
`logs/jax-sections-<job>.{out,err}`. Look for `PASS` and
`runs/sections_<job>/sections.json`. A centerline controller with privileged
map access exercises the 25 labeled starts. This is a simulator check. It
does not train or measure a learned policy. For a local CPU test, use a fresh
output path and run

```bash
JAX_PLATFORMS=cpu python -m jax_race.section_smoke --source ../marl_race --out runs/sections_cpu
```

**J1.** To prepare additional maps, use
`python -m jax_race.behavior_data ../marl_race --panel balanced --split train`.
Panels are `smoke`, `balanced`, `circle`, `single`, `blend` and `all`.
Omit the split to include train, selection and final_test. Only balanced maps
carry V4 section labels. The inventory preserves source assignments and IDs.
Use `sample_sections(rows, split, skill, n, seed, severity)` for repeatable
draws with replacement. The sampler balances available severity bins,
directions and maps before choosing a section.

**J2.** Construct `SectionEnv(data, name, split)` per converted balanced map.
Use `task.index(section_id)` for a local integer index. Scalar
`task.reset(key, index)` returns the existing 70 inputs and a section state.
`task.step(key, state, action)` takes normalized steering rate and acceleration
and returns observation, state, reward and done. Both methods support
`jax.jit` and `jax.vmap`. Keep batches on one map, mask finished rows and
reset explicitly. Reject `RESET_FAILED` after 32 unsuccessful spawn attempts
or an invalid index. The task records signed progress, interpolated entry,
exit and handoff times (−1 until reached), quality and terminal reason.

The task uses the pinned JAX single-track simulator, stock raster collision
checks, a half-width centerline boundary and a reference speed capped at
8 m/s. A rolling approach precedes the core and a neighbor-aware exit.
The deadline is the greater of 2 seconds and three reference traversal
times. Handoffs require acceptable speed, sideslip and heading. These
conditions adapt V4 to JAX physics. No Torch checkpoints or PPO training
are needed.

## J3 and J4 independent behavioral specialists

From the `behavioral-sections` checkout on Wahab, use the GPU and test
environment from J2 and the sibling V4 map checkout. Keep this checkout on
the submitted commit until the jobs finish.

```bash
mkdir -p logs
SEED=42 BACKBONE=P1 bash scripts/hpc/specialists.sh --smoke "$HOME/marl_race" | tee logs/j4-submit.log
ROOT=$(sed -n 's/^Results in //p' logs/j4-submit.log | tail -1)
cat "$ROOT/jobs.txt"
squeue -u "$USER"
```

The launcher creates a unique output directory. A CPU job tests the code and
prepares the maps, then one GPU trains the backbone. Five single-GPU array
tasks train independently with up to three running at once. CPU assembly
waits for all five. Inspect the same directory after completion.

```bash
sacct -X -j "$(awk '{print $2}' "$ROOT/jobs.txt" | paste -sd,)" --format=JobID,JobName%22,State,Elapsed,ExitCode
grep PASS "$ROOT"/jax-j4-assemble-*.out
cat "$ROOT/summary.csv"
```

Smoke mode trains for 256 decisions per stage on `pilot_3C_38` and uses
eight fixed selection starts per stage on `round4_048`. Expect five rows in
`summary.csv` and 1,536 cumulative training decisions in `bank/run.json`.
Zero handoffs are possible during this short pipeline check. To run the full
protocol in a fresh directory, use

```bash
SEED=42 BACKBONE=P1 bash scripts/hpc/specialists.sh --full "$HOME/marl_race"
```

**J3.** The full P1 run cycles through the 16 Phase 1B training tracks.
`BACKBONE=P0` uses the circle for pretraining only. Each run trains a fresh
110-input PPO actor. Both laps and sections add 20 signed curvature and 20
width samples at 0.5 m intervals out to 10 m to the original 70 inputs.
Old 70-input checkpoints stay on the pilot path. A lap starts at a random
position with a rolling speed of 2 m/s. Signed progress earns reference
traversal time. The deadline is five times the reference duration with a
15 s minimum and an 8,000-tick cap. Training also stops stalled laps.

**J4.** Each task starts from the same frozen J3 policy, trains one rank-4
adapter and a fresh local critic, and samples only its matching sections.
Training rotates up to four eligible maps per update and balances severity
and direction within each map. Full updates use 128 environments × 480 ticks,
three PPO epochs and 48 minibatches. Evaluation decisions are excluded.

| Stage | Maximum decisions |
|---|---:|
| P1 or P0 backbone | 1,843,200 |
| L1 acceleration (A) | 614,400 |
| L2 braking (B) | 614,400 |
| L3 sustained cornering (S) | 245,760 |
| L4 tight cornering (T) | 860,160 |
| L5 reversal (R) | 368,640 |

Each full specialist compares its untreated backbone and every update on
the same 64 starts across eligible tracks from the six-map selection split.
Final-test maps stay untouched. Checkpoints rank by handoff success, shorter
successful traversal time and then progress. After half the allocation,
three successive checks with at least 95% success and less than 1% time
improvement can stop training early. Each stage saves `training.jsonl` and
`best/`. The summary distinguishes actual decisions from the selected
checkpoint step. Assembly verifies the seed, protocol, parent checksum,
frozen weights and both LoRA layers before saving `bank/weights.msgpack`.
Route 0 bypasses adaptation. Routes 1–5 use L1–L5 in order. The run ends
at bank assembly, before selector training.

## Seed 42 convergence on Wahab

Use the J4 GPU environment on `behavioral-sections` and the same sibling
V4 map checkout. This experiment creates its own run directory. The older
`specialists.sh` command still runs the original J3/J4 experiment.

```bash
cd "$HOME/jax_race"
mkdir -p logs
bash scripts/hpc/convergence.sh --smoke "$HOME/marl_race" | tee logs/cv-smoke.log
ROOT=$(sed -n 's/^Results in //p' logs/cv-smoke.log | tail -1)
squeue -u "$USER"
```

Once the smoke jobs finish, check the output and start the full run.

```bash
cat "$ROOT/summary.csv"
cat "$ROOT/matched.csv"
test -s "$ROOT/report.done" &&
    bash scripts/hpc/convergence.sh --full "$HOME/marl_race" | tee logs/cv-full.log
ROOT=$(sed -n 's/^Results in //p' logs/cv-full.log | tail -1)
```

Every job logs inside the printed directory. The smoke run uses one training
and one selection map. Expect seven stage summaries, two matched checkpoints
at 1,280 and 1,440 driving decisions, eight full-lap controls and 30 section
comparisons. A smoke result checks execution only.

```bash
sacct -X -j "$(awk '{print $2}' "$ROOT/jobs.txt" | paste -sd,)" --format=JobID,JobName%24,State,Elapsed,ExitCode
tail -n 3 "$ROOT"/jax-cv-*.out
```

Keep the checkout at the same commit. If interrupted, wait for the recorded
jobs to leave the queue and run `bash scripts/hpc/convergence.sh --resume "$ROOT"`.
This skips completed stages and restores interrupted learners at the most recent
evaluation with Adam state, map-specific simulator states and random keys.
Work since that checkpoint is replayed. A completed study stays closed.

### Section selection

The training set replaces `hairpin_to_hairpin_02` in Phase 1B with
`pilot_3A_15`, `pilot_3B_28`, `pilot_3A_07`, `pilot_3B_20` and `pilot_3B_33`.
The six selection maps gain `pilot_3A_02`, `pilot_3B_29` and `round4_030`.
No final-test maps are used. After capping the reference profile at 8 m/s,
acceleration and braking require at least 0.5 m/s of change in the intended
direction across the core. Excluded labels remain visible in the catalog.

Complete-linkage clustering runs separately by split and skill. It bounds
the length ratio at 1.10 and the RMS differences in signed curvature,
width and speed at 0.02 per metre, 0.15 m and 0.30 m/s respectively.
Each test applies separately to the approach (2 m for A, otherwise 4 m),
the core resampled to 51 points, and the next 10 m. This yields 461 eligible
training sections in 289 clusters and 206 selection sections in 148 clusters.

The fixed 3,072,000-decision backbone drives eight starts on each eligible
training section. Within a skill, geometry mass G is shared evenly across
available severity bins, then directions, then clusters and members.
Weakness W = 0.1 + 0.9 × [0.75 × (1 − handoff success) + 0.25 × (1 − progress)].
The target probability is 0.5 G + 0.5 GW / sum(GW). The scheduler balances
map exposure by observed starts and samples sections conditionally within
each map. Compare `sampling.csv` with each `L*/exposure.csv` to check actual
counts. Selection scores never set these probabilities.

### Training and evaluation

Slurm runs preparation, flat PPO, backbone probes, the five independent
specialists (at most three GPUs in parallel), assembly, then the selector
and controls in parallel, and finally the report. Each training job uses
one GPU. The selector learns six options, with a deterministic frozen driver
and a five-tick maximum duration. Terminals and rollout boundaries truncate
options. Returns and advantages account for actual duration.

| Learner | First convergence check | Maximum training decisions | Rollout |
|---|---:|---:|---:|
| Flat PPO including shared prefix | 12,288,000 | 24,576,000 | 128 × 480 |
| Each specialist after the fork | 614,400 | 3,072,000 | 128 × 120 |
| Selector after assembly | 6,144,000 | 24,576,000 | 128 × 480 |

Flat PPO continues uninterrupted through the budget grid even after its
first convergence, preserving later comparison points. Specialists and the
selector stop on convergence or at the cap. All stages save current weights
at every evaluation and retain a separate best checkpoint, ranked by
success, successful reference-relative pace and progress. Full-lap checks
use 16 fixed starts per map every 614,400 cumulative training decisions.
The selector also records its first update and final step. Section checks
use four fixed starts per eligible section every 61,440 training decisions.
Means give equal weight to maps for laps and to clusters for sections.

Two adjacent windows of three checks must be stable. Changes in mean
success must be under one percentage point and changes in mean successful
pace and paired traversal time under 1%. Within-window deviations may
reach three percentage points or 3% respectively. The latest three checks
must all achieve 95% success and, for full laps, at least 90% on every map.
A plateau below target, regression, or exhausted allocation is recorded
separately. `first_convergence` dates the confirming check.

The report charges the selector for the shared prefix once, all five actual
specialist budgets including discarded updates, and every selector-controlled
driving tick. `matched.csv` pairs flat and selector checkpoints at identical
training costs only. Backbone probe interactions appear separately and in
`selector_including_probes`. Validation interactions are excluded. The
paired time gain is positive when the selector is faster on common successes.
Use `summary.csv` and `curves.csv` for learning histories, `controls.csv` for
the backbone, fixed adapters, random and privileged geometry routes, and
`transfer.csv` for the six frozen drivers on each of five section skills.
Per-map and per-cluster breakdowns accompany those tables.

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

## Emergent multi-track experiments on Wahab

These jobs are independent of the Phase 1B scaling benchmark. Each starts from scratch with the same seed, backbone initialization and balanced 16-track schedule. The earlier single-track pilot still uses its original checkpoint graph.

| Task | Policy | Decaying exploration | Adapter orthogonality |
|---|---|---|---|
| 0 | F0 flat PPO | off | off |
| 1 | J0 joint PPO | off | off |
| 2 | J1 joint PPO | on | off |
| 3 | J2 joint PPO | off | on |
| 4 | J3 joint PPO | on | on |

From a clean checkout with the Wahab GPU environment and sibling marl_race repo, run

```bash
source .venv/bin/activate
python -m jax_race.emergent prepare &&
    bash scripts/hpc/submit_emergent.sh --smoke
```

The smoke chain runs all five policies for four updates on two training maps, then evaluates ten checkpoints on the first selection map. Check the printed root for a 10-row summary.csv. Submit the full study separately with

```bash
SEED=42 ACTIVE=4 bash scripts/hpc/submit_emergent.sh
```

ACTIVE accepts 4, 8 or 16 to keep both checkpoints on complete track cycles. Each GPU array allows three concurrent tasks. Leave the checkout on the submitted commit until jobs complete. The wrapper prints a unique root and submits training, six dependent selection tasks and CPU aggregation. A complete run writes 60 track-level rows to summary.csv. Track JSON also retains paired episode slots, outcomes, duration in ticks, switches and route counts. Use a fresh submission for another seed. Checkpoints contain model weights and metadata only.

Training uses 2,048 active environments, six macros per update, K=5, 3 epochs and 48 minibatches. Checkpoint directory names 6144000 and 12288000 count nominal slots at updates 100 and 200. See decisions and track_decisions in run.json for executed counts excluding terminal padding. The schedules use executed ticks divided by the nominal budget at rollout start. Each case has config.json and training.csv. Joint diagnostics include sampled valid ticks (base then five adapters), greedy macro shares for the five adapters, raw router entropy, effective sampled route count, mean squared adapter cosine similarity and per-layer residual norms.

Joint cases train both critics, backbone, five anonymous rank-4 adapters and manager together. They exclude the base bypass and routing entropy bonus. No skill labels or utilization quotas enter training. J1/J3 mix in uniform routing with a cosine decay from 0.30 to zero by 50% of the budget. PPO reuses each rollout's mixture coefficient. J2/J3 penalize squared cosine similarity of the effective weight updates within each layer. The coefficient rises linearly from zero at 5% to 0.001 at 20%. Inactive adapters remain fixed references with unchanged Adam moments.

Evaluation uses the six Phase 1A selection tracks and 64 deterministic paired starts per track (reset seed 10042). Every 100 ticks with at least 20 remaining, joint policies branch from each active simulator state with shared random keys. Force the first five ticks using each adapter or the base and return to greedy routing thereafter. Discounted 5- and 20-tick returns mask terminal padding. Regret and spread compare the five eligible adapters only. Gain compares against a first-macro base intervention. Near-best means regret at most 0.0001. These averages weight sampled states equally within a track. They measure local alternatives along each policy's own trajectory. They do not enter training. Use the existing single-track eval command with --route base or --route 1 through 5 for fixed whole-lap controls.
