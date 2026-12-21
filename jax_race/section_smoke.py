"""Replay each training section of a pinned track with a simple diagnostic controller."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

from .behavior_data import prepare
from .maps import SKILLS
from .section_scoring import INVALID_HANDOFF, SUCCESS, TIMEOUT, timeout
from .sections import REASONS, RESET_FAILED, SectionEnv


def control(task, state):
    # Centerline pursuit has privileged access for diagnostics only.
    x, y, delta, v, yaw, _, _ = state.sim.cartesian_states[0]
    s = state.sim.frenet_states[0, 0]
    tx, ty, _ = task.env.track.frenet_to_cartesian_jax(s + 0.7 + 0.14 * v, 0.0, 0.0)
    dx, dy = tx - x, ty - y
    k = 2 * (dy * j.cos(yaw) - dx * j.sin(yaw)) / j.maximum(0.01, dx**2 + dy**2)
    target = j.arctan((task.p.lf + task.p.lr) * k)
    brake = task.profile.at(s * task.scale)[3]
    return j.array(
        [
            (target - delta) / (task.dt * task.p.sv_max),
            (0.92 * brake - v) / (0.15 * task.p.a_max),
        ]
    )


def run(task, seed):
    """Exercise mixed IDs in a single compiled batch, then replay fixed starts."""
    ids = j.arange(len(task.sections), dtype=j.int32)
    reset = jax.jit(jax.vmap(task.reset))
    keys = jax.random.split(jax.random.key(seed), len(ids) + 1)
    obs, start = reset(keys[1:], ids)
    replay = reset(keys[1:], ids)
    for a, b in zip(jax.tree.leaves((obs, start)), jax.tree.leaves(replay)):
        np.testing.assert_array_equal(a, b)
    failed = np.flatnonzero(np.asarray(start.score.reason) == RESET_FAILED)
    if len(failed):
        raise RuntimeError(f"Rolling reset rejected: {[task.ids[i] for i in failed]}")
    if (
        obs.shape != (len(ids), 70)
        or not np.isfinite(obs).all()
        or np.any(start.initial >= 0)
        or np.any(start.sim.collisions)
        or np.any(start.sim.cartesian_states[:, 0, 3] <= 0)
        or not np.all(start.reference_s > 0)
    ):
        raise RuntimeError("Invalid rolling reset")
    print(f"{task.name}: verified {len(ids)} paired rolling resets", flush=True)

    @jax.jit
    def advance(key, state):
        actions = jax.vmap(lambda s: control(task, s))(state)
        return jax.vmap(task.step)(jax.random.split(key, len(ids)), state, actions)

    # Advance one tick with the deadline deliberately moved into the approach.
    expiring = start._replace(
        score=start.score._replace(elapsed=timeout(start.reference_s) - task.dt / 2)
    )
    _, timed, _, timed_done = advance(keys[0], expiring)
    if not np.all(timed_done) or not np.all(timed.score.reason == TIMEOUT):
        raise RuntimeError("Section timeout probe failed")

    state = start
    returns = j.zeros(len(ids))
    deadlines = timeout(start.reference_s)
    for n in range(int(np.ceil(np.max(deadlines) / task.dt)) + 2):
        obs, state, reward, done = advance(jax.random.fold_in(keys[0], n), state)
        returns += reward
        if not (np.isfinite(obs).all() and np.isfinite(reward).all()):
            raise RuntimeError(f"Non-finite observation or reward at tick {n}")
        if np.all(done):
            break
    else:
        raise RuntimeError("Section deadline missed")

    _, frozen, padding, done = advance(keys[0], state)
    for a, b in zip(jax.tree.leaves(state), jax.tree.leaves(frozen)):
        np.testing.assert_array_equal(a, b)
    if np.any(padding) or not np.all(done):
        raise RuntimeError("Invalid terminal padding")
    end = jax.device_get(state)
    rows = []
    for i, section in enumerate(task.sections):
        reason = int(end.score.reason[i])
        if reason in (SUCCESS, INVALID_HANDOFF) and not (
            0
            < end.entry_s[i]
            <= end.exit_s[i]
            <= end.score.arrival[i]
            <= deadlines[i] + 1e-5
        ):
            raise RuntimeError(f"Invalid crossing times: {task.ids[i]}")
        rows.append(
            {
                "section_id": task.ids[i],
                "skill": section["skill"],
                "severity": section["severity_bin"],
                "approach_m": -float(start.initial[i]),
                "start_speed": float(start.sim.cartesian_states[i, 0, 3]),
                "reference_s": float(start.reference_s[i]),
                "deadline_s": float(deadlines[i]),
                "entry_s": float(end.entry_s[i]),
                "exit_s": float(end.exit_s[i]),
                "arrival_s": float(end.score.arrival[i]),
                "reason": REASONS[reason],
                "ticks": int(end.sim.step[i]),
                "progress": float(end.score.progress[i]),
                "total_reward": float(returns[i]),
            }
        )
    if {r["skill"] for r in rows if r["reason"] == "success"} != set(SKILLS):
        raise RuntimeError(
            "Expected at least one valid handoff per skill under diagnostic controller"
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("../marl_race"))
    parser.add_argument("--data", type=Path, default=Path("data/behavior"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--require-gpu", action="store_true")
    args = parser.parse_args()
    if args.require_gpu and (jax.default_backend() != "gpu" or jax.device_count() != 1):
        raise RuntimeError(f"Expected a single GPU, got {jax.devices()}")
    print(jax.devices(), flush=True)
    args.out.mkdir(parents=True, exist_ok=False)
    (row,) = prepare(args.source, args.data)
    task = SectionEnv(args.data, row["name"], "train")
    rows = run(task, args.seed)
    counts = {
        k: dict(Counter(r["reason"] for r in rows if r["skill"] == k)) for k in SKILLS
    }
    report = {
        "seed": args.seed,
        "commit": os.environ.get("JAX_RACE_COMMIT"),
        "device": str(jax.devices()[0]),
        "track": task.name,
        "counts": counts,
        "episodes": rows,
    }
    (args.out / "sections.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )
    print(json.dumps(counts, indent=2))
    print(f"PASS: {len(rows)} section episodes, {args.out}/sections.json")


if __name__ == "__main__":
    main()
