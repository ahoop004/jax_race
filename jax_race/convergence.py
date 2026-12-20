"""One deterministic lap per fixed reset key, isolated from PPO and its RNG."""

import jax
import jax.numpy as j
import numpy as np

from .env import batched
from .policy import net


def displacement(s, next_s, length):
    return (next_s - s + length / 2) % length - length / 2


def evaluator(env, episodes=64, seed=10042):
    reset, step = batched(env)
    init, key = jax.random.split(jax.random.key(seed))
    x, state = reset(jax.random.split(init, episodes))
    length = float(env.track.length)
    limit = env.params.max_steps

    @jax.jit
    def race(p, key, x, state):
        def tick(carry):
            key, obs, s, alive, count, progress, lap, crash = carry
            key, sim = jax.random.split(key)
            action = j.tanh(net(p["base"], obs))
            nx, ns, _, done = step(jax.random.split(sim, episodes), s, action)
            ds = displacement(
                s.frenet_states[:, 0, 0], ns.frenet_states[:, 0, 0], length
            )
            hit = alive & ns.collisions[:, 0]
            finish = alive & (ns.num_laps[:, 0] >= 1) & ~hit
            return (
                key,
                nx,
                ns,
                alive & ~done,
                count + alive,
                progress + j.where(alive, ds, 0),
                lap | finish,
                crash | hit,
            )

        empty = j.zeros(episodes, bool)
        result = jax.lax.while_loop(
            lambda c: c[3].any() & (c[4].max() < limit),
            tick,
            (
                key,
                x,
                state,
                ~empty,
                j.zeros(episodes, j.int32),
                j.zeros(episodes, j.float32),
                empty,
                empty,
            ),
        )
        return result[3:]

    def evaluate(p):
        alive, count, distance, lap, crash = jax.device_get(race(p, key, x, state))
        if alive.any() or not np.isfinite(distance).all():
            raise RuntimeError("invalid evaluation rollout")
        progress = np.where(lap, 1.0, np.clip(distance / length, 0, 1))
        seconds = count[lap] * env.params.timestep * env.params.timestep_ratio
        return {
            "clean_completion_rate": float(lap.mean()),
            "normalized_progress": float(progress.mean()),
            "collision_rate": float(crash.mean()),
            "timeout_rate": float((~lap & ~crash).mean()),
            "lap_time_s": float(seconds.mean()) if lap.any() else None,
            "median_lap_time_s": float(np.median(seconds)) if lap.any() else None,
        }

    return evaluate


def summarize(rows):
    def first(rate, consecutive=1):
        return next(
            (
                r
                for i, r in enumerate(rows)
                if i + consecutive <= len(rows)
                and all(
                    t["clean_completion_rate"] >= rate
                    for t in rows[i : i + consecutive]
                )
            ),
            {},
        )

    x = [r["nominal_decisions"] for r in rows]
    y = [r["normalized_progress"] for r in rows]
    return {
        "first_completion": first(1 / 64).get("nominal_decisions"),
        "d50": first(0.5).get("nominal_decisions"),
        "d90": first(0.9).get("nominal_decisions"),
        "d95": first(0.95).get("nominal_decisions"),
        "stable_d95": first(0.95, 3).get("nominal_decisions"),
        "t90_s": first(0.9).get("training_s"),
        "progress_auc": float(np.trapezoid(y, x) / x[-1]),
        "best_reliable_lap_s": min(
            (r["lap_time_s"] for r in rows if r["clean_completion_rate"] >= 0.95),
            default=None,
        ),
    }
