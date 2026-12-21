"""Frozen full-lap ablations paired with archived anonymous manager races."""

import argparse
import json
import os
from pathlib import Path
from statistics import mean

import jax
import numpy as np

from .counterfactual import evaluate
from .env import simulator
from .policy import K, N
from .run import load
from .zero_shot import EPISODES, LIMIT, SEED, TRACKS, table, validate_map

CASES = ("J0", "J1", "J2", "J3")
BUDGETS = (6144000, 12288000)
ROUTES = ("base", "A1", "A2", "A3", "A4", "A5", "random")
RANDOM_SEED = 20042


def schedules(index):
    # Common random numbers across checkpoints, independent across track and slot.
    shape = (LIMIT // K, EPISODES)
    for i, label in enumerate(ROUTES[:-1]):
        yield label, np.full(shape, i, np.int32)
    rng = np.random.default_rng([RANDOM_SEED, index])
    yield "random", rng.integers(1, N, size=shape, dtype=np.int32)


def validate(row, label):
    episodes = row["episodes"]
    if [e["slot"] for e in episodes] != list(range(EPISODES)):
        raise ValueError("incomplete or reordered slots")
    ticks = np.asarray([e["ticks"] for e in episodes])
    steps = np.asarray([e["steps"] for e in episodes])
    if (
        ticks.shape != (EPISODES, N)
        or (ticks < 0).any()
        or not np.array_equal(ticks.sum(1), steps)
        or not np.array_equal(ticks.sum(0), row["ticks"])
        or min(steps) < 1
        or max(steps) > LIMIT
    ):
        raise ValueError("invalid decision counts")
    if label in ("random", "learned"):
        if ticks[:, 0].any():
            raise ValueError("unexpected bypass")
    elif not np.array_equal(ticks[:, ROUTES.index(label)], steps) or row["switches"]:
        raise ValueError("fixed route changed")
    if row["completion"] != mean(int(e["finish"]) for e in episodes):
        raise ValueError("completion mismatch")


def sources(root):
    weights = {}
    signature = None
    for c in CASES:
        for b in BUDGETS:
            p, m = load(root / c / str(b))
            if (
                m["case"],
                m["nominal_decisions"],
                m["mode"],
                m["routing"],
                m["smoke"],
                m["limit"],
            ) != (c, b, "emergent", "anonymous", False, LIMIT):
                raise ValueError(f"wrong checkpoint {c}/{b}")
            sig = (m["seed"], m["commit"], m["tracks"], m["active"])
            if signature is None:
                signature = sig
            if sig != signature:
                raise ValueError("mixed experiments")
            weights[c, b] = (p, m)
    return weights


def references(root, name, weights):
    refs = {}
    for r in json.loads((root / (name + ".json")).read_text()):
        k = (r["case"], r["budget"])
        if r["case"] == "F0":
            continue
        if k not in weights or k in refs:
            raise ValueError("unexpected source row")
        m = weights[k][1]
        if (r["track"], r["seed"], r["sha256"]) != (name, m["seed"], m["sha256"]):
            raise ValueError("learned policy mismatch")
        validate(r, "learned")
        refs[k] = r
    if refs.keys() != weights.keys():
        raise ValueError("missing learned reference")
    return refs


def run_track(data, out, index, weights):
    name = "jr_" + TRACKS[index]
    spec = validate_map(data, name)
    env = simulator(data, name, LIMIT)
    if not np.isclose(env.track.length, spec["length_m"], rtol=0.002):
        raise ValueError(name)
    race = evaluate(env, EPISODES, seed=SEED)
    plans = [(label, jax.device_put(a)) for label, a in schedules(index)]
    rows = []
    for (c, b), (p, m) in weights.items():
        for label, plan in plans:
            metrics = race(p, False, False, routes=plan)
            validate(metrics, label)
            rows.append(
                dict(case=c, budget=b, sha256=m["sha256"], route=label, **metrics)
            )
            print(name, c, b, label, metrics["completion"], flush=True)
    result = dict(
        track=name,
        commit=os.getenv("JAX_RACE_COMMIT"),
        reset_seed=SEED,
        random_seed=RANDOM_SEED,
        rows=rows,
    )
    out.mkdir(parents=True, exist_ok=True)
    with (out / (name + ".json")).open("x") as f:
        json.dump(result, f, allow_nan=False)


def compare(label, pairs):
    episodes = [e for r, _ in pairs for e in r["episodes"]]
    ratios = [
        100 * (1 - x["steps"] / y["steps"])
        for r, ref in pairs
        for x, y in zip(r["episodes"], ref["episodes"])
        if x["finish"] and y["finish"]
    ]
    first = pairs[0][1]
    completion = mean(r["completion"] for r, _ in pairs)
    return dict(
        case=first["case"],
        budget=first["budget"],
        seed=first["seed"],
        route=label,
        episodes=len(episodes),
        completion=completion,
        progress=mean(r["progress"] for r, _ in pairs),
        collision_rate=mean(r["collisions"] for r, _ in pairs),
        timeout_rate=mean(r["timeouts"] for r, _ in pairs),
        delta_pp=100 * (completion - mean(ref["completion"] for _, ref in pairs)),
        paired_successes=len(ratios),
        faster_pct=mean(ratios) if ratios else None,
        switches=sum(r["switches"] for r, _ in pairs),
    )


def summarize(out, refs):
    groups = {}
    tracks = []
    commits = set()
    for name, learned in refs.items():
        part = json.loads((out / (name + ".json")).read_text())
        commits.add(part["commit"])
        if (part["track"], part["reset_seed"], part["random_seed"]) != (
            name,
            SEED,
            RANDOM_SEED,
        ):
            raise ValueError("mismatched track or seeds")
        expected = [(c, b, r) for c, b in learned for r in ROUTES]
        if [(r["case"], r["budget"], r["route"]) for r in part["rows"]] != expected:
            raise ValueError("incomplete route matrix")
        for r in part["rows"] + [dict(v, route="learned") for v in learned.values()]:
            c, b, label = r["case"], r["budget"], r["route"]
            ref = learned[c, b]
            if r["sha256"] != ref["sha256"]:
                raise ValueError("wrong checkpoint")
            validate(r, label)
            groups.setdefault((c, b, label), []).append((r, ref))
            tracks.append(
                dict(
                    track=name, lap_time_s=r["lap_time_s"], **compare(label, [(r, ref)])
                )
            )
    if len(commits) != 1:
        raise ValueError("mixed evaluator revisions")
    table(out / "by_track.csv", tracks)
    table(out / "summary.csv", [compare(k[2], v) for k, v in groups.items()])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("op", choices=("check", "run", "summarize"))
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--task", type=int, choices=range(len(TRACKS)))
    ap.add_argument("--data", type=Path, default=Path("data"))
    a = ap.parse_args()
    weights = sources(a.root)
    names = ["jr_" + t for t in TRACKS]
    refs = {n: references(a.root, n, weights) for n in names}
    if a.op == "check":
        for n in names:
            validate_map(a.data, n)
        print("Verified 8 checkpoints, 6 selection maps and 3072 learned episodes")
    elif a.out is None or a.out.resolve() == a.root.resolve():
        ap.error("provide a separate --out")
    elif a.op == "summarize":
        summarize(a.out, refs)
    elif a.task is None:
        ap.error("--task required")
    else:
        run_track(a.data, a.out, a.task, weights)


if __name__ == "__main__":
    main()
