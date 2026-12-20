"""Frozen Phase 1A checkpoints on the six selection tracks."""

import argparse
import csv
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import jax
import yaml

from .convergence import evaluator
from .env import simulator
from .maps import convert
from .phase1a import SHAPES, TASKS
from .run import digest, load

TRACKS = (
    "practice_speed_01",
    "practice_braking_01",
    "practice_sweeper_03",
    "practice_hairpin_05",
    "chicane_04",
    "round4_048",
)
BUDGETS = (1843200, 6144000, 12288000)
EPISODES, SEED, LIMIT = 64, 10042, 4000
RATES = (
    "clean_completion_rate",
    "normalized_progress",
    "collision_rate",
    "timeout_rate",
)


def checkpoints(root):
    for label, seed in TASKS:
        for budget in BUDGETS:
            path = root / f"{label}_{seed}" / "checkpoints" / str(budget)
            meta = json.loads((path / "run.json").read_text())
            envs, macros = SHAPES[label]
            expected = {
                "mode": "flat",
                "routing": "base",
                "track": "jr_pilot_3C_38",
                "seed": seed,
                "nominal_decisions": budget,
                "updates": budget // 61440,
                "envs": envs,
                "macros": macros,
            }
            if any(meta.get(k) != v for k, v in expected.items()):
                raise ValueError(f"wrong checkpoint metadata: {path}")
            yield (
                path,
                {
                    "configuration": label,
                    "seed": seed,
                    "nominal_decisions": budget,
                    "decisions": meta["decisions"],
                    "sha256": meta["sha256"],
                },
            )


def prepare(root, data, skills):
    for path, info in checkpoints(root):
        if digest((path / "weights.msgpack").read_bytes()) != info["sha256"]:
            raise ValueError(f"checkpoint checksum mismatch: {path}")
    print("Verified 45 Phase 1A checkpoints")
    maps = {
        m["map_id"]: m
        for m in json.loads((skills / "behavioral_sections.json").read_text())["maps"]
    }
    for track in TRACKS:
        row = maps[track]
        if row["split"] != "selection":
            raise ValueError(f"unexpected split for {track}")
        name = "jr_" + track
        if not (data / name).exists():
            convert(skills, row, data)
        meta = validate_map(data, name)
        if not math.isclose(meta["length_m"], row["length_m"], rel_tol=0.002):
            raise ValueError(f"map length mismatch: {name}")
    print("Verified six selection tracks")


def validate_map(data, name):
    folder = data / name
    meta = json.loads((folder / "meta.json").read_text())
    if meta["split"] != "selection" or "jr_" + meta["map_id"] != name:
        raise ValueError(f"expected selection map {name}")
    spec = yaml.safe_load((folder / (name + ".yaml")).read_text())
    if spec["origin"][2] != 0:
        raise ValueError(f"rotated raster: {name}")
    for f in (spec["image"], name + "_centerline.csv"):
        if not (folder / f).is_file():
            raise FileNotFoundError(folder / f)
    return meta


def evaluate_track(root, data, out, task):
    track = TRACKS[task]
    name = "jr_" + track
    meta = validate_map(data, name)
    env = simulator(data, name, LIMIT)
    if not math.isclose(env.track.length, meta["length_m"], rel_tol=0.002):
        raise ValueError(f"unexpected simulator length: {name}")
    evaluate = evaluator(env, episodes=EPISODES, seed=SEED)
    out.mkdir(parents=True, exist_ok=True)
    dest = out / (track + ".json")
    if dest.exists():
        raise FileExistsError(dest)
    rows = []
    for path, info in checkpoints(root):
        params, loaded = load(path)
        if loaded["sha256"] != info["sha256"]:
            raise ValueError(f"checkpoint changed: {path}")
        metrics = evaluate(params)
        row = dict(track=track, **info, episodes=EPISODES, eval_seed=SEED, **metrics)
        rows.append(row)
        print(f"{track} {len(rows)}/45", json.dumps(row), flush=True)
    temp = dest.with_suffix(".tmp")
    temp.write_text(
        json.dumps(
            {
                "source": str(root.resolve()),
                "commit": os.getenv("JAX_RACE_COMMIT"),
                "backend": jax.default_backend(),
                "rows": rows,
            },
            allow_nan=False,
            indent=2,
        )
    )
    temp.replace(dest)


def table(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows, keys):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    result = []
    for key, group in sorted(groups.items()):
        stats = {k: mean(r[k] for r in group) for k in RATES}
        if "seed" not in keys:
            # Average maps within each seed before estimating between-seed variation.
            by_seed = defaultdict(list)
            for r in group:
                by_seed[r["seed"]].append(r["clean_completion_rate"])
            stats["completion_seed_sd"] = stdev(mean(v) for v in by_seed.values())
        if "track" in keys:
            counts = [round(r["clean_completion_rate"] * r["episodes"]) for r in group]
            stats["successful_laps"] = sum(counts)
            stats["lap_time_s"] = (
                sum(n * r["lap_time_s"] for n, r in zip(counts, group) if n)
                / sum(counts)
                if sum(counts)
                else None
            )
        result.append({**dict(zip(keys, key)), **stats})
    return result


def summarize(root, out):
    expected = [info for _, info in checkpoints(root)]
    rows = []
    for track in TRACKS:
        report = json.loads((out / (track + ".json")).read_text())
        if report["source"] != str(root.resolve()) or len(report["rows"]) != len(
            expected
        ):
            raise ValueError(f"incomplete or mismatched sweep: {track}")
        for row, info in zip(report["rows"], expected):
            for k, v in dict(
                track=track, episodes=EPISODES, eval_seed=SEED, **info
            ).items():
                if row[k] != v:
                    raise ValueError(f"unexpected {k} in {track}")
            rows.append(row)
    table(out / "results.csv", rows)
    keys = ["configuration", "nominal_decisions"]
    table(out / "by_track.csv", aggregate(rows, ["track", *keys]))
    table(out / "by_checkpoint.csv", aggregate(rows, [*keys, "seed"]))
    table(out / "summary.csv", aggregate(rows, keys))
    print(f"{len(rows)} comparisons, {len(rows) * EPISODES} episodes")
    print((out / "summary.csv").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "evaluate", "summarize"])
    parser.add_argument("source", type=Path)
    parser.add_argument("--skills", type=Path, default=Path("../marl_race/maps/skills"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--task", type=int, choices=range(len(TRACKS)))
    a = parser.parse_args()
    if a.action == "prepare":
        prepare(a.source, a.data, a.skills)
    elif not a.out:
        parser.error("--out required")
    elif a.action == "summarize":
        summarize(a.source, a.out)
    elif a.task is None:
        parser.error("--task required")
    else:
        evaluate_track(a.source, a.data, a.out, a.task)


if __name__ == "__main__":
    main()
