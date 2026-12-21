"""J3/J4. Train a preview backbone and five independent LoRA policies."""

import argparse
import csv
import json
import os
from pathlib import Path

import chex
import jax
import jax.numpy as j
import numpy as np

from .behavior_data import SMOKE, V4, _prepare_map, inventory, load_map, sample_sections
from .maps import SKILLS
from .multitrack import inventory as training_tracks
from .policy import initialize
from .preview import OBS_DIM, FullLapEnv
from .run import digest, load, save
from .section_scoring import RUNNING, SUCCESS
from .sections import RESET_FAILED, SectionEnv
from .zero_shot import TRACKS

UPDATES = (30, 10, 10, 4, 14, 6)
SELECTION_SEED = 10042


def prepare(root, source, seed, backbone, smoke):
    data = root / "data"
    data.mkdir(parents=True, exist_ok=False)
    train = [SMOKE] if smoke else [m["map_id"] for m in training_tracks()]
    selection = ["round4_048"] if smoke else list(TRACKS)
    flat = train if backbone == "P1" else ["circle_map"]
    maps = {m["map_id"]: m for m in inventory(source)}
    fingerprints = {}
    for split, names in [
        ("train", sorted(set(train + flat))),
        ("selection", selection),
    ]:
        for name in names:
            row = maps[name]
            if row["split"] != split:
                raise ValueError(f"{name} outside {split}")
            _prepare_map(source / "maps", data, row)
            fingerprints[name] = load_map(data, row["name"])[0]["signature"]
    stages = [{"train": flat, "selection": selection}]
    for skill in SKILLS:

        def eligible(names, skill=skill):
            return [
                m
                for m in names
                if any(s["skill"] == skill for s in maps[m]["sections"])
            ]

        stage = {"train": eligible(train), "selection": eligible(selection)}
        if not all(stage.values()):
            raise ValueError(f"Missing {skill} examples")
        stages.append(stage)
    config = {
        "seed": seed,
        "backbone": backbone,
        "smoke": smoke,
        "inventory": V4,
        "commit": os.environ.get("JAX_RACE_COMMIT"),
        "obs_dim": OBS_DIM,
        "envs": 8 if smoke else 128,
        "steps": 16 if smoke else 480,
        "epochs": 1 if smoke else 3,
        "minibatches": 2 if smoke else 48,
        "validation": 8 if smoke else 64,
        "updates": [2] * 6 if smoke else list(UPDATES),
        "stages": stages,
        "maps": fingerprints,
    }
    (root / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"Prepared {len(fingerprints)} tracks for {backbone}, seed {seed}")


def settings(root):
    raw = (root / "config.json").read_bytes()
    cfg = json.loads(raw)
    if cfg["inventory"] != V4 or cfg["obs_dim"] != OBS_DIM:
        raise ValueError("Unexpected behavioral protocol")
    if cfg["commit"] and cfg["commit"] != os.environ.get(
        "JAX_RACE_COMMIT", cfg["commit"]
    ):
        raise ValueError("Different JAX checkout")
    cfg["protocol"] = digest(raw)
    return cfg


def make_task(root, cfg, route, name, split):
    data = root / "data"
    track = "jr_" + name
    meta, _, _ = load_map(data, track)
    if meta["signature"] != cfg["maps"][name]:
        raise ValueError(f"Changed map: {name}")
    if route:
        return SectionEnv(data, track, split, preview=True)
    return FullLapEnv(data, track, split)


def indices(task, split, route, n, seed):
    row = {"name": task.name, "split": split, "sections": task.sections}
    draws = sample_sections([row], split, SKILLS[route - 1], n, seed=seed)
    return [task.index(s["section_id"]) for _, s in draws]


def evaluator(task, route, n, seed):
    """Frozen keys pair the untreated backbone with every adapter candidate."""
    from .specialist_ppo import action

    key, init = jax.random.split(jax.random.key(seed))
    keys = jax.random.split(init, n)
    if route:
        ids = j.array(indices(task, "selection", route, n, seed))
        args = (keys, ids)
    else:
        args = (keys,)
    x, state = jax.jit(jax.vmap(task.reset))(*args)
    if np.any((state.score if route else state).reason == RESET_FAILED):
        raise RuntimeError(f"Invalid validation start on {task.name}")

    @jax.jit
    def evaluate(p, x, state, key):
        def tick(carry):
            x, state, rng, _, t = carry
            rng, k = jax.random.split(rng)
            u = action(p, x, route)
            x, state, _, done = jax.vmap(task.step)(jax.random.split(k, n), state, u)
            return x, state, rng, done, t + 1

        _, result, _, _, _ = jax.lax.while_loop(
            lambda c: (~j.all(c[3])) & (c[4] < 8000),
            tick,
            (x, state, key, j.zeros(n, bool), j.int32(0)),
        )
        item = result.score if route else result
        return item.reason, item.progress, item.arrival if route else item.elapsed

    return lambda p: evaluate(p, x, state, key)


def validation(root, cfg, route):
    names = cfg["stages"][route]["selection"]
    evaluators = []
    for i, name in enumerate(names):
        n = (cfg["validation"] + i) // len(names)
        task = make_task(root, cfg, route, name, "selection")
        evaluators.append(evaluator(task, route, n, SELECTION_SEED + i))

    def evaluate(p):
        results = []
        for run in evaluators:
            chex.clear_trace_counter()
            results.append(run(p))
        reasons, progress, times = [np.concatenate(v) for v in zip(*results)]
        if (
            np.isin(reasons, (RUNNING, RESET_FAILED)).any()
            or not np.isfinite(progress + times).all()
        ):
            raise RuntimeError("Incomplete or invalid validation")
        ok = reasons == SUCCESS
        return {
            "success": float(ok.mean()),
            "progress": float(progress.mean()),
            "seconds": float(times[ok].mean()) if ok.any() else None,
        }

    return evaluate


def rank(metrics):
    return (metrics["success"], -(metrics["seconds"] or np.inf), metrics["progress"])


def plateau(history):
    recent = history[-3:]
    return (
        len(recent) == 3
        and all(m["success"] >= 0.95 and (m["seconds"] or 0) > 0 for m in recent)
        and min(m["seconds"] for m in recent) > 0.99 * recent[0]["seconds"]
    )


def training_groups(root, cfg, route, key):
    """Keep each map's simulator state across visits, with up to four active per update."""
    from .specialist_ppo import build_collector

    names = cfg["stages"][route]["train"]
    active = max(k for k in (1, 2, 4) if k <= len(names) and cfg["envs"] % k == 0)
    width = cfg["envs"] // active
    groups = {}
    rng = np.random.default_rng([cfg["seed"], route])
    order = rng.permutation(len(names))
    for u in range(cfg["updates"][route]):
        parts = []
        for index in order[(u * active + np.arange(active)) % len(names)]:
            name = names[index]
            if name not in groups:
                task = make_task(root, cfg, route, name, "train")
                ids = (
                    indices(task, "train", route, 1024, cfg["seed"] + int(index))
                    if route
                    else None
                )
                start, collect = build_collector(task, route, width, cfg["steps"], ids)
                groups[name] = [start(jax.random.fold_in(key, int(index))), collect]
            parts.append(groups[name])
        yield parts


def check_frozen(parent, child, route):
    """Verify every frozen tensor and reject a specialist with a zero update."""
    for group in ("base", "hl", "manager"):
        for a, b in zip(
            jax.tree.leaves(parent[group]), jax.tree.leaves(child[group]), strict=True
        ):
            np.testing.assert_array_equal(a, b, err_msg=f"{group} changed")
    mask = np.arange(5) != route - 1
    for (a, b), (aa, bb) in zip(parent["bank"], child["bank"], strict=True):
        for old, new in ((a, aa), (b, bb)):
            np.testing.assert_array_equal(np.asarray(old)[mask], np.asarray(new)[mask])
        delta = np.asarray(aa[route - 1]) @ np.asarray(bb[route - 1])
        if not np.isfinite(delta).all() or not np.any(delta):
            raise ValueError("Expected a finite nonzero LoRA update on both layers")


def read_stage(root, cfg, route):
    folder = f"L{route}" if route else "backbone"
    p, meta = load(root / folder / "best")
    budget = cfg["updates"][route] * cfg["envs"] * cfg["steps"]
    if (
        meta["protocol"] != cfg["protocol"]
        or meta["route"] != route
        or meta["seed"] != cfg["seed"]
        or meta["obs_dim"] != OBS_DIM
        or p["base"]["w1"].shape != (OBS_DIM, 128)
        or meta["mode"] != ("specialist" if route else "flat")
        or meta["allocated"] != budget
        or not 0 < meta["selected_steps"] <= meta["decisions"] <= budget
    ):
        raise ValueError(f"Incompatible checkpoint: {folder}")
    if not route and (
        meta["selected_steps"] != budget or any(np.any(b) for _, b in p["bank"])
    ):
        raise ValueError("Expected unadapted backbone trained for its full allocation")
    return p, meta


def train(root, cfg, route):
    from .specialist_ppo import build_update

    folder = root / (f"L{route}" if route else "backbone")
    folder.mkdir()
    key = jax.random.fold_in(jax.random.key(cfg["seed"]), route)
    init, roll, opt_key = jax.random.split(key, 3)
    p = initialize(init, obs_dim=OBS_DIM)
    parent_sha = None
    if route:
        parent, meta = read_stage(root, cfg, 0)
        parent_sha = meta["sha256"]
        p = {**parent, "ll": p["ll"]}  # Independent local value function.
    lr = 1e-4 if route else 3e-4
    opt, update = build_update(p, route, lr, cfg["epochs"], cfg["minibatches"])
    steps = cfg["steps"]
    batch_size = steps * cfg["envs"]
    total = batch_size * cfg["updates"][route]
    history = []
    best = None
    validate = validation(root, cfg, route)
    baseline = validate(p) if route else None
    with (folder / "training.jsonl").open("x") as log:
        for u, parts in enumerate(training_groups(root, cfg, route, roll), 1):
            batches, checks = [], []
            expected = batch_size // len(parts)
            for group in parts:
                chex.clear_trace_counter()
                group[0], batch, metrics = group[1](p, group[0], expected)
                checks.append(metrics)
                batches.append(batch)
            for m in jax.device_get(checks):
                if m["reset_failed"] or m["decisions"] != expected:
                    raise RuntimeError(f"Invalid rollout for route {route}: {m}")
            batch = jax.tree.map(lambda *v: j.concatenate(v, axis=1), *batches)
            p, opt, loss = update(p, opt, batch, jax.random.fold_in(opt_key, u))
            if not np.isfinite(float(loss)):
                raise FloatingPointError("Nonfinite PPO loss")
            row = {
                "update": u,
                "decisions": u * batch_size,
                "loss": float(loss),
                "reward": float(batch["r"].mean()),
                "episodes": int(batch["done"].sum()),
            }
            if route or u * batch_size == total:
                result = validate(p)
                history.append(result)
                row.update(result)
                if best is None or rank(result) > rank(best[1]):
                    best = (p, result, u * batch_size)
            line = json.dumps(row, allow_nan=False)
            print(line, file=log, flush=True)
            print(line, flush=True)
            if (
                route
                and not cfg["smoke"]
                and u * batch_size >= total / 2
                and plateau(history)
            ):
                break
    selected, result, selected_steps = best
    if route:
        check_frozen(parent, selected, route)
    save(
        folder / "best",
        selected,
        {
            "mode": "specialist" if route else "flat",
            "obs_dim": OBS_DIM,
            "seed": cfg["seed"],
            "route": route,
            "skill": SKILLS[route - 1] if route else "base",
            "protocol": cfg["protocol"],
            "parent": parent_sha,
            "allocated": total,
            "decisions": u * batch_size,
            "selected_steps": selected_steps,
            "baseline": baseline,
            "validation": result,
        },
    )


def assemble(root, cfg):
    base, meta = read_stage(root, cfg, 0)
    bank = base["bank"]
    rows = []
    for route, skill in enumerate(SKILLS, 1):
        p, m = read_stage(root, cfg, route)
        if m["parent"] != meta["sha256"] or m["skill"] != skill:
            raise ValueError(f"Wrong specialist for route {route}")
        check_frozen(base, p, route)
        bank = jax.tree.map(
            lambda a, b, i=route - 1: a.at[i].set(b[i]), bank, p["bank"]
        )
        rows.append(
            {
                "route": route,
                "skill": skill,
                "decisions": m["decisions"],
                "selected_steps": m["selected_steps"],
                "backbone_success": m["baseline"]["success"],
                "backbone_progress": m["baseline"]["progress"],
                "backbone_seconds": m["baseline"]["seconds"],
                **m["validation"],
                "sha256": m["sha256"],
            }
        )
    p = {**base, "bank": bank}
    # The critic and manager are not used by the frozen driving bank.
    save(
        root / "bank",
        p,
        {
            "mode": "bank",
            "seed": cfg["seed"],
            "obs_dim": OBS_DIM,
            "protocol": cfg["protocol"],
            "parent": meta["sha256"],
            "skills": rows,
            "cumulative_decisions": meta["decisions"]
            + sum(r["decisions"] for r in rows),
        },
    )
    with (root / "summary.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"PASS: verified five independent adapters in {root}/bank")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=["prepare", "backbone", "train", "assemble"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=Path("../marl_race"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--backbone", choices=("P0", "P1"), default="P1")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--route", type=int, choices=range(1, 6))
    args = parser.parse_args()
    if (args.op == "train") != (args.route is not None):
        parser.error("Only train requires --route")
    if args.op == "prepare":
        prepare(args.root, args.source, args.seed, args.backbone, args.smoke)
    elif args.op == "assemble":
        assemble(args.root, settings(args.root))
    else:
        train(args.root, settings(args.root), args.route or 0)


if __name__ == "__main__":
    main()
