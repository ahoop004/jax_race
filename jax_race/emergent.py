"""Matched multi-track flat and anonymous joint PPO experiments."""

import argparse
import csv
import json
import os
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

from .counterfactual import evaluate
from .env import simulator
from .maps import convert
from .multitrack import TrackGroup, collect_groups, inventory, prepare, schedule
from .policy import MODES, K, Mode, N, initialize, net, optimizer
from .ppo import updater
from .run import load, save
from .specialization import (
    joint_optimizer,
    probabilities,
    schedule_coefficients,
    similarities,
)
from .zero_shot import TRACKS, validate_map

CASES = ("F0", "J0", "J1", "J2", "J3")
JOINT = Mode("anonymous", MODES["emergent"].train, (None,))


@jax.jit
def diagnostics(p, traj):
    lo, hi = traj
    probs = probabilities(net(p["manager"], hi["x"]), 0.0)
    sampled = j.sum(jax.nn.one_hot(lo["z"], N) * lo["valid"][..., None], axis=(0, 1))
    greedy = j.mean(jax.nn.one_hot(j.argmax(probs, -1), N - 1), axis=(0, 1))
    entropy = -j.sum(probs * j.log(j.maximum(probs, 1e-30)), -1).mean()
    i, k = j.triu_indices(N - 1, 1)
    sim = j.mean(similarities(p["bank"])[:, i, k] ** 2)
    norms = j.stack([j.linalg.norm(a @ b, axis=(-2, -1)) for a, b in p["bank"]])
    return sampled, greedy, entropy, sim, norms


def train(root, data, case, seed, active, smoke):
    names = ["jr_" + r["map_id"] for r in inventory()]
    total, updates, mini, limit = 2048, 200, 48, 4000
    if smoke:
        names = names[:2]
        total, updates, mini, limit, active = 4, 4, 2, 13, 2
    if active not in ((2,) if smoke else (4, 8, 16)):
        raise ValueError(
            "choose 4, 8 or 16 active tracks for complete cycles at update 100"
        )
    mode = MODES["flat"] if case == "F0" else JOINT
    out = root / case
    out.mkdir(parents=True, exist_ok=False)
    batch = total * 6 * K
    meta = {
        "case": case,
        "seed": seed,
        "tracks": names,
        "active": active,
        "smoke": smoke,
        "commit": os.getenv("JAX_RACE_COMMIT"),
        "mode": "flat" if case == "F0" else "emergent",
        "routing": mode.routing,
        "envs": total,
        "macros": 6,
        "minibatches": mini,
        "epochs": 3,
        "lr": 0.0003,
        "limit": limit,
        "nominal_budget": batch * updates,
        "backend": jax.default_backend(),
        "jax": jax.__version__,
    }
    (out / "config.json").write_text(json.dumps(meta, indent=2))
    key = jax.random.key(seed)
    p = initialize(key)
    mk, ok = jax.random.split(jax.random.fold_in(key, 1))
    tx = optimizer(p, mode, 0.0003) if case == "F0" else joint_optimizer(0.0003)
    opt = tx.init(p)
    update = updater(mode, tx, 3, mini)
    groups = [
        TrackGroup(
            data,
            name,
            total // active,
            jax.random.fold_in(mk, i),
            limit=limit,
            routing=mode.routing,
        )
        for i, name in enumerate(names)
    ]
    counts = np.zeros(len(names), np.int64)
    visits = np.zeros_like(counts)
    with (out / "training.csv").open("x") as f:
        for n, ids in enumerate(schedule(len(names), active, updates, seed), 1):
            eps, w = schedule_coefficients(case, counts.sum() / (batch * updates))
            traj, valid = collect_groups(groups, ids, p, j.asarray(eps, j.float32))
            lo, _hi = traj
            row = {
                "update": n,
                "epsilon": eps,
                "orth_weight": w,
                "tracks": ids.tolist(),
                "valid": np.asarray(valid).tolist(),
                "return_per_tick": float(lo["r"].sum() / lo["valid"].sum()),
                "laps": int(lo["lap"].sum()),
                "collisions": int(lo["collision"].sum()),
            }
            if case != "F0":
                selected, greedy, h, sim, norms = jax.device_get(diagnostics(p, traj))
                shares = selected / selected.sum()
                row.update(
                    selected_ticks=selected.tolist(),
                    greedy_share=greedy.tolist(),
                    entropy=float(h),
                    effective_routes=float(
                        np.exp(-sum(x * np.log(x) for x in shares if x > 0))
                    ),
                    similarity=float(sim),
                    norms=norms.tolist(),
                )
            p, opt, loss = update(
                p, opt, traj, jax.random.fold_in(ok, n - 1), j.asarray(w, j.float32)
            )
            counts[ids] += np.asarray(valid)
            visits[ids] += 1
            row.update(
                loss=float(loss),
                decisions=int(counts.sum()),
                nominal_decisions=n * batch,
            )
            if not np.isfinite(row["loss"]):
                raise FloatingPointError(row)
            if n == 1:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            if n % 10 == 0 or smoke:
                print(case, n, row["decisions"], row["loss"], flush=True)
            if n in (updates // 2, updates):
                if visits.min() != visits.max() or not all(
                    np.isfinite(x).all() for x in jax.tree.leaves(jax.device_get(p))
                ):
                    raise RuntimeError("invalid checkpoint")
                save(
                    out / str(n * batch),
                    p,
                    dict(
                        meta,
                        updates=n,
                        nominal_decisions=n * batch,
                        decisions=int(counts.sum()),
                        cumulative_decisions=int(counts.sum()),
                        track_decisions=counts.tolist(),
                    ),
                )


def assess(root, data, index, smoke):
    name = "jr_" + TRACKS[index]
    spec = validate_map(data, name)
    env = simulator(data, name, 25 if smoke else 4000)
    if not np.isclose(env.track.length, spec["length_m"], rtol=0.002):
        raise ValueError(name)
    run_eval = evaluate(env, 4 if smoke else 64)
    rows = []
    reference = None
    for case in CASES:
        for budget in (240, 480) if smoke else (6144000, 12288000):
            p, m = load(root / case / str(budget))
            if (m["case"], m["nominal_decisions"], m["smoke"]) != (case, budget, smoke):
                raise ValueError(case)
            signature = (m["seed"], m["active"], m["tracks"], m["commit"])
            if reference is None:
                reference = signature
            if signature != reference:
                raise ValueError("mismatched experiments")
            metrics = run_eval(p, case != "F0")
            rows.append(
                dict(
                    track=name,
                    case=case,
                    budget=budget,
                    seed=m["seed"],
                    sha256=m["sha256"],
                    decisions=m["decisions"],
                    **metrics,
                )
            )
            print(name, case, budget, metrics["completion"], flush=True)
    path = root / (name + ".json")
    with path.open("x") as f:
        json.dump(rows, f, allow_nan=False)


def summarize(root, smoke):
    rows = []
    tracks = TRACKS[:1] if smoke else TRACKS
    for t in tracks:
        part = json.loads((root / ("jr_" + t + ".json")).read_text())
        expected = [
            (c, b, "jr_" + t)
            for c in CASES
            for b in ((240, 480) if smoke else (6144000, 12288000))
        ]
        if [(r["case"], r["budget"], r["track"]) for r in part] != expected:
            raise ValueError(t)
        for r in part:
            if len(r.pop("episodes")) != (4 if smoke else 64):
                raise ValueError("incomplete episodes")
        rows.extend(part)
    if len({r["seed"] for r in rows}) != 1:
        raise ValueError("inconsistent seeds")
    for c, b, _ in expected:
        if len({r["sha256"] for r in rows if (r["case"], r["budget"]) == (c, b)}) != 1:
            raise ValueError("inconsistent weights")
    with (root / "summary.csv").open("x") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("operation", choices=("prepare", "train", "evaluate", "summarize"))
    ap.add_argument("--root", type=Path)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument(
        "--skills", type=Path, default=Path.home() / "marl_race/maps/skills"
    )
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--active", type=int, default=4)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.operation == "prepare":
        prepare(a.skills, a.data)
        maps = {
            m["map_id"]: m
            for m in json.loads((a.skills / "behavioral_sections.json").read_text())[
                "maps"
            ]
        }
        for t in TRACKS:
            name = "jr_" + t
            if maps[t]["split"] != "selection":
                raise ValueError(t)
            if not (a.data / name).exists():
                convert(a.skills, maps[t], a.data)
            if not np.isclose(
                validate_map(a.data, name)["length_m"], maps[t]["length_m"], rtol=0.002
            ):
                raise ValueError(t)
        print("Verified six selection tracks")
    elif not a.root:
        ap.error("--root required")
    elif a.task < 0:
        ap.error("invalid task")
    elif a.operation == "train":
        train(a.root, a.data, CASES[a.task], a.seed, a.active, a.smoke)
    elif a.operation == "evaluate":
        assess(a.root, a.data, a.task, a.smoke)
    else:
        summarize(a.root, a.smoke)


if __name__ == "__main__":
    main()
