"""Phase 1B.1 flat PPO scaling with balanced, persistent track groups."""

import argparse
import csv
import json
import os
import subprocess
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import jax
import numpy as np

from .multitrack import TrackGroup, collect_groups, inventory, prepare, schedule
from .policy import MODES, K, initialize, optimizer
from .ppo import updater

ACTIVE = (1, 2, 4, 8, 16)
WARMUP, MEASURED = 32, 96
SEED = 42


@contextmanager
def gpu_samples(path):
    """Identify this process's GPU even when Slurm exposes other cards to NVML."""
    proc = None
    with path.open("w") as f:
        if jax.default_backend() == "gpu":
            try:
                listing = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-compute-apps=pid,gpu_uuid",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=10,
                )
                uuid = next(
                    row[1].strip()
                    for row in csv.reader(listing)
                    if len(row) == 2 and row[0].strip() == str(os.getpid())
                )
                proc = subprocess.Popen(
                    [
                        "nvidia-smi",
                        "-i",
                        uuid,
                        "--query-gpu=timestamp,utilization.gpu,memory.used,power.draw",
                        "--format=csv,noheader,nounits",
                        "-lms",
                        "500",
                    ],
                    stdout=f,
                )
            except (OSError, subprocess.SubprocessError, StopIteration) as exc:
                print("GPU telemetry unavailable", repr(exc))
        try:
            yield
        finally:
            if proc:
                proc.terminate()
                proc.wait()


def telemetry(path):
    usage, memory = [], []
    for row in csv.reader(path.read_text().splitlines()):
        if len(row) == 4:
            try:
                util, mem = float(row[1]), float(row[2])
            except ValueError:
                continue
            usage.append(util)
            memory.append(mem)
    return {
        "gpu_samples": len(usage),
        "gpu_util_pct": round(float(np.mean(usage)), 2) if usage else None,
        "peak_mib": max(memory, default=None),
    }


def benchmark(data, out, task, smoke=False):
    start = perf_counter()
    compile_events = []

    def timing(event, seconds, **kwargs):
        if event == "/jax/core/compile/backend_compile_duration":
            compile_events.append(seconds)

    jax.monitoring.register_event_duration_secs_listener(timing)
    out.mkdir(parents=True, exist_ok=False)
    names = ["jr_" + r["map_id"] for r in inventory()]
    if smoke:
        names = names[:2]
        active, total, warmup, measured, minibatches = 2, 4, 2, 2, 2
    else:
        active, total, warmup, measured, minibatches = (
            ACTIVE[task],
            2048,
            WARMUP,
            MEASURED,
            48,
        )
    width = total // active
    batch = total * 6 * K
    config = {
        "commit": os.getenv("JAX_RACE_COMMIT"),
        "jax": jax.__version__,
        "backend": jax.default_backend(),
        "device": jax.devices()[0].device_kind,
        "smoke": smoke,
        "tracks": names,
        "seed": SEED,
        "active": active,
        "width": width,
        "macros": 6,
        "epochs": 3,
        "minibatches": minibatches,
        "warmup": warmup,
        "measured": measured,
        "nominal_batch": batch,
        "lr": 0.0003,
    }
    (out / "config.json").write_text(json.dumps(config, indent=2))
    key = jax.random.key(SEED)
    p = initialize(key)
    mapkey, optimkey = jax.random.split(jax.random.fold_in(key, 1))
    mode = MODES["flat"]
    tx = optimizer(p, mode, config["lr"])
    opt = tx.init(p)
    update = updater(mode, tx, 3, minibatches)
    groups = []
    for i, name in enumerate(names):
        groups.append(TrackGroup(data, name, width, jax.random.fold_in(mapkey, i)))
        jax.block_until_ready(groups[-1].carry)
        print("ready", name, flush=True)
    setup = perf_counter() - start
    plan = iter(schedule(len(names), active, warmup + measured, SEED))
    visits = np.zeros(len(names), int)
    valid = np.zeros(len(names), int)
    collect_times, ppo_times = [], []
    with (out / "updates.csv").open("x") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "update",
                "phase",
                "track_indices",
                "valid_counts",
                "collection_s",
                "ppo_s",
                "loss",
                "backend_compile_s",
            ]
        )

        def step(n, phase, p, opt):
            ids = next(plan)
            before = len(compile_events)
            t = perf_counter()
            traj, counts = jax.block_until_ready(collect_groups(groups, ids, p))
            split = perf_counter()
            p, opt, loss = jax.block_until_ready(
                update(p, opt, traj, jax.random.fold_in(optimkey, n))
            )
            end = perf_counter()
            if not np.isfinite(float(loss)):
                raise FloatingPointError("nonfinite PPO loss")
            counts = np.asarray(counts)
            writer.writerow(
                [
                    n + 1,
                    phase,
                    ids.tolist(),
                    counts.tolist(),
                    split - t,
                    end - split,
                    float(loss),
                    sum(compile_events[before:]),
                ]
            )
            f.flush()
            if phase == "steady":
                visits[ids] += 1
                valid[ids] += counts
                collect_times.append(split - t)
                ppo_times.append(end - split)
            if n < warmup or (n + 1) % 16 == 0:
                print(
                    phase,
                    n + 1,
                    "valid",
                    counts.sum(),
                    "seconds",
                    round(end - t, 3),
                    flush=True,
                )
            return p, opt

        for n in range(warmup):
            p, opt = step(n, "warmup", p, opt)
        warmup_s = perf_counter() - start - setup
        compiled = sum(compile_events)
        with gpu_samples(out / "gpu.csv"):
            begin = perf_counter()
            for n in range(warmup, warmup + measured):
                p, opt = step(n, "steady", p, opt)
            elapsed = perf_counter() - begin
    if not np.all(visits == measured * active // len(names)):
        raise RuntimeError("unbalanced measured window")
    exposure = {
        name: {
            "visits": int(visits[i]),
            "nominal": int(visits[i] * batch // active),
            "valid": int(valid[i]),
        }
        for i, name in enumerate(names)
    }
    (out / "tracks.json").write_text(json.dumps(exposure, indent=2))
    result = dict(
        case="smoke" if smoke else f"M{task + 1}",
        active_tracks=active,
        envs_per_track=width,
        setup_s=setup,
        warmup_s=warmup_s,
        backend_compile_s=compiled,
        steady_compile_s=sum(compile_events) - compiled,
        steady_s=elapsed,
        collection_s=sum(collect_times),
        ppo_s=sum(ppo_times),
        nominal=measured * batch,
        decisions=int(valid.sum()),
        decisions_per_s=int(valid.sum()) / elapsed,
        **telemetry(out / "gpu.csv"),
    )
    result = {k: round(v, 4) if isinstance(v, float) else v for k, v in result.items()}
    (out / "summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


def summarize(root):
    rows = []
    reference = None
    for i, active in enumerate(ACTIVE, 1):
        folder = root / f"M{i}"
        row = json.loads((folder / "summary.json").read_text())
        config = json.loads((folder / "config.json").read_text())
        tracks = json.loads((folder / "tracks.json").read_text())
        if (
            row["active_tracks"] != active
            or row["case"] != folder.name
            or config["smoke"]
            or len(tracks) != 16
            or any(v["nominal"] != MEASURED * 61440 // 16 for v in tracks.values())
            or sum(v["valid"] for v in tracks.values()) != row["decisions"]
        ):
            raise ValueError(f"incomplete benchmark: {folder}")
        common = {k: v for k, v in config.items() if k not in ("width", "active")}
        if reference is not None and common != reference:
            raise ValueError(f"configuration mismatch: {folder}")
        reference = common
        rows.append(row)
    with (root / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print((root / "summary.csv").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "run", "summarize"])
    parser.add_argument("--skills", type=Path, default=Path("../marl_race/maps/skills"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--task", type=int, choices=range(5))
    parser.add_argument("--smoke", action="store_true")
    a = parser.parse_args()
    if a.action == "prepare":
        prepare(a.skills, a.data)
    elif not a.root:
        parser.error("--root required")
    elif a.action == "summarize":
        summarize(a.root)
    elif a.task is None:
        parser.error("--task required")
    else:
        benchmark(
            a.data, a.root / ("smoke" if a.smoke else f"M{a.task + 1}"), a.task, a.smoke
        )


if __name__ == "__main__":
    main()
