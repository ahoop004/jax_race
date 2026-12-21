"""Train one architecture stage or evaluate a frozen checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as j
import numpy as np
from flax import serialization

from .env import batched, simulator
from .maps import lookup
from .policy import MODES, K, N, initialize, optimizer
from .ppo import collector, updater


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def save(path, p, meta):
    weights = serialization.to_bytes(jax.device_get(p))
    fields = dict(meta, sha256=digest(weights))
    path.mkdir(parents=True, exist_ok=False)
    (path / "weights.msgpack").write_bytes(weights)
    (path / "run.json").write_text(json.dumps(fields, indent=2) + "\n")


def load(path):
    meta = json.loads((path / "run.json").read_text())
    raw = (path / "weights.msgpack").read_bytes()
    if digest(raw) != meta["sha256"]:
        raise ValueError("checkpoint checksum mismatch")
    return jax.device_put(
        serialization.from_bytes(
            initialize(jax.random.key(0), obs_dim=meta.get("obs_dim", 70)), raw
        )
    ), meta


def run(args, observer=None):
    evaluate = args.mode == "eval"
    parent = None
    if args.source:
        p, parent = load(args.source)
        if parent.get("obs_dim", 70) != 70:
            raise ValueError("Preview checkpoints require the behavioral environment")
    else:
        p = initialize(jax.random.key(args.seed))
    if evaluate and not parent:
        raise ValueError("evaluation needs --source")
    name = parent["mode"] if evaluate else args.mode
    mode = MODES[name]
    if not evaluate:
        if (parent and parent["mode"]) not in mode.parents:
            raise ValueError(f"{name} requires {mode.parents}")
        if parent and parent["seed"] != args.seed:
            raise ValueError("keep training seed fixed across stages")
        if args.route:
            raise ValueError("--route is evaluation-only")
    if not evaluate and (args.envs * args.macros) % args.minibatches:
        raise ValueError("minibatches must divide envs * macros")
    routing = args.route or mode.routing
    if (
        evaluate
        and parent.get("routing") == "anonymous"
        and args.route in (None, "learned")
    ):
        routing = "anonymous"
    spec = json.loads((args.data / args.track / "meta.json").read_text())
    if not evaluate and spec["split"] != "train":
        raise ValueError("training on a held-out map is prohibited")
    table = None
    if routing == "labels" or evaluate:
        sections = json.loads((args.data / args.track / "sections.json").read_text())
        table = j.asarray(lookup(sections, spec["length_m"]))
    if args.out.exists():
        raise FileExistsError(args.out)
    e = simulator(args.data, args.track, args.limit)
    if abs(e.track.length / spec["length_m"] - 1) > 0.002:
        raise ValueError("track length mismatch")
    key = jax.random.fold_in(
        jax.random.key(args.seed), 0 if evaluate else list(MODES).index(name) + 1
    )
    init, rollkey, optimkey = jax.random.split(key, 3)
    carry = (rollkey, *batched(e)[0](jax.random.split(init, args.envs)))
    # Evaluation labels are read only after actions are chosen unless explicitly requested.
    collect = collector(
        e,
        routing,
        table if routing == "labels" else None,
        args.macros,
        evaluate,
        frozen_driver=name == "selector",
    )
    if not evaluate:
        tx = optimizer(p, mode, args.lr)
        opt = tx.init(p)
        update = updater(mode, tx, args.epochs, args.minibatches)
    alive = np.ones(args.envs, bool)
    steps = np.zeros(args.envs, int)
    returns = np.zeros(args.envs)
    finishes = np.zeros(args.envs, bool)
    crashes = np.zeros(args.envs, bool)
    usage = np.zeros(N, int)
    cross = np.zeros((N, N), int)
    loops = (
        (args.limit + K * args.macros - 1) // (K * args.macros)
        if evaluate
        else args.updates
    )
    if observer is not None:
        if evaluate or name != "flat":
            raise ValueError("Phase 1A requires flat training")
        observer.start(e, p)
    for n in range(loops):
        start = perf_counter()
        carry, traj = collect(p, carry)
        lo = traj[0]
        if not evaluate:
            p, opt, loss = update(p, opt, traj, jax.random.fold_in(optimkey, n))
            if not np.isfinite(float(loss)):
                raise FloatingPointError("nonfinite PPO loss")
        valid = np.asarray(lo["valid"]).copy()
        done = np.asarray(lo["done"])
        if evaluate:
            # Exactly one race per reset key, ignoring the auto-reset episodes.
            valid &= alive[None, :] & ((np.cumsum(done, axis=0) - done) == 0)
            alive &= ~done.any(0)
            tags = np.asarray(table)[
                np.floor(np.asarray(lo["s"]) / e.track.length % 1 * len(table)).astype(
                    int
                )
                % len(table)
            ]
            np.add.at(cross, (tags[valid], np.asarray(lo["z"])[valid]), 1)
        usage += np.bincount(np.asarray(lo["z"])[valid], minlength=N)
        steps += valid.sum(0)
        returns += (np.asarray(lo["r"]) * valid).sum(0)
        finishes |= (np.asarray(lo["lap"]) & valid).any(0)
        crashes |= (np.asarray(lo["collision"]) & valid).any(0)
        if not evaluate:
            if observer is not None:
                observer.update(
                    n + 1, p, int(steps.sum()), float(loss), perf_counter() - start
                )
            print(n + 1, int(steps.sum()), float(loss), usage.tolist(), flush=True)
        elif not alive.any():
            break
    meta = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    meta.update(
        routing=routing,
        decisions=int(steps.sum()),
        usage=usage.tolist(),
        parent_sha256=parent and parent["sha256"],
        backend=jax.default_backend(),
        jax=jax.__version__,
        split=spec["split"],
    )
    if evaluate:
        if alive.any():
            raise RuntimeError("unfinished evaluation")
        meta.update(
            behavior_by_route=cross.tolist(),
            finish_rate=float(finishes.mean()),
            contact_rate=float(crashes.mean()),
            episodes=[
                {
                    "slot": i,
                    "steps": int(steps[i]),
                    "seconds": float(steps[i]) * 0.05,
                    "finished": bool(finishes[i]),
                    "collision": bool(crashes[i]),
                    "reward": float(returns[i]),
                }
                for i in range(args.envs)
            ],
        )
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out / "evaluation.json").write_text(json.dumps(meta, indent=2) + "\n")
    else:
        meta["cumulative_decisions"] = meta["decisions"] + (
            parent["cumulative_decisions"] if parent else 0
        )
        if not all(np.isfinite(v).all() for v in jax.tree.leaves(p)):
            raise FloatingPointError("nonfinite parameters")
        if observer is not None:
            meta["nominal_decisions"] = args.updates * args.envs * args.macros * K
        save(args.out, p, meta)
    return meta


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=[*MODES, "eval"])
    parser.add_argument("track")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument(
        "--route", choices=["labels", "random", "learned", "base", *map(str, range(N))]
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=0.0003)
    for key, default in {
        "envs": 8,
        "macros": 8,
        "updates": 1,
        "epochs": 3,
        "minibatches": 2,
        "limit": 4000,
    }.items():
        parser.add_argument("--" + key, type=int, default=default)
    return parser


if __name__ == "__main__":
    a = options().parse_args()
    if min(a.envs, a.macros, a.updates, a.epochs, a.minibatches, a.limit, a.lr) <= 0:
        raise ValueError("expected positive training parameters")
    print(json.dumps(run(a)))
