"""Paired deterministic races and first-option interventions on immutable states."""

import jax
import jax.numpy as j
import numpy as np

from .convergence import displacement
from .env import batched
from .policy import K, N, net
from .ppo import GAMMA


def choose(p, x):
    return 1 + j.argmax(net(p["manager"], x)[:, 1:], -1).astype(j.int32)


def evaluate(env, episodes, seed=10042, interval=100):
    reset, step = batched(env)
    init, key = jax.random.split(jax.random.key(seed))
    x, state = reset(jax.random.split(init, episodes))
    state = state.replace(num_laps=state.num_laps.astype(j.int32))
    start = (key, x, state, j.ones(episodes, bool))
    limit = env.params.max_steps
    length = float(env.track.length)
    if interval % K or limit % K:
        raise ValueError("use full macro intervals")

    @jax.jit
    def advance(p, carry, route):
        def tick(c, _):
            key, x, s, alive = c
            key, sim = jax.random.split(key)
            nx, ns, r, d = step(
                jax.random.split(sim, episodes),
                s,
                j.tanh(net(p["base"], x, p["bank"], route)),
            )
            collision = ns.collisions[:, 0]
            lap = (ns.num_laps[:, 0] >= 1) & ~collision
            ds = displacement(
                s.frenet_states[:, 0, 0], ns.frenet_states[:, 0, 0], length
            )
            return (key, nx, ns, alive & ~(d | collision | lap)), (
                j.where(alive, r, 0.0),
                alive,
                j.where(alive, ds, 0.0),
                alive & lap,
                alive & collision,
            )

        result, (r, v, ds, lap, hit) = jax.lax.scan(tick, carry, None, length=K)
        return (
            result,
            (r * GAMMA ** j.arange(K)[:, None]).sum(0),
            v.sum(0),
            ds.sum(0),
            lap.any(0),
            hit.any(0),
        )

    # The selected and alternative branches reuse the exact simulation key stream.
    # Call the same compiled kernel for each route, avoiding extra raster traces.
    pick = jax.jit(choose)

    def probe(p, c):
        candidates = []
        for i in range(N):
            branch, r, *_ = advance(p, c, j.full(episodes, i, j.int32))
            score = r
            for offset in range(K, 20, K):
                branch, extra, *_ = advance(p, branch, pick(p, branch[1]))
                score = score + GAMMA**offset * extra
            candidates.append(j.stack((r, score), axis=1))
        return np.asarray(j.stack(candidates, axis=-1))

    def race(p, joint, probes=True, *, routes=None):
        # A supplied macro schedule never advances the simulator RNG.
        if routes is not None:
            if joint or routes.shape != (limit // K, episodes):
                raise ValueError("expected a non-joint route schedule")
        c = start
        steps = np.zeros(episodes, int)
        distance = np.zeros(episodes)
        lap = np.zeros(episodes, bool)
        crash = np.zeros(episodes, bool)
        usage = np.zeros((episodes, N), int)
        switches = np.zeros(episodes, int)
        previous = None
        selected, returns = [], []
        for tick in range(0, limit, K):
            if routes is not None:
                route = routes[tick // K]
            else:
                route = pick(p, c[1]) if joint else j.zeros(episodes, j.int32)
            if joint and probes and tick % interval == 0 and tick + 20 <= limit:
                alive = np.asarray(c[-1])
                selected.append(np.asarray(route)[alive])
                returns.append(probe(p, c)[alive])
            c, _, duration, ds, finish, hit = advance(p, c, route)
            duration, ds, finish, hit, ids = jax.device_get(
                (duration, ds, finish, hit, route)
            )
            usage[np.arange(episodes), ids] += duration
            if previous is not None:
                switches += (duration > 0) & (ids != previous)
            previous = ids
            steps += duration
            distance += ds
            lap |= finish
            crash |= hit
            if not np.asarray(c[-1]).any():
                break
        if np.asarray(c[-1]).any() or not np.isfinite(distance).all():
            raise RuntimeError("invalid race")
        row = {
            "completion": float(lap.mean()),
            "progress": float(
                np.where(lap, 1.0, np.clip(distance / length, 0, 1)).mean()
            ),
            "collisions": float(crash.mean()),
            "timeouts": float((~lap & ~crash).mean()),
            "lap_time_s": float(
                steps[lap].mean() * env.params.timestep * env.params.timestep_ratio
            )
            if lap.any()
            else None,
            "ticks": usage.sum(axis=0).tolist(),
            "switches": int(switches.sum()),
            "episodes": [
                {
                    "slot": i,
                    "steps": int(steps[i]),
                    "finish": bool(lap[i]),
                    "collision": bool(crash[i]),
                    "switches": int(switches[i]),
                    "ticks": usage[i].tolist(),
                }
                for i in range(episodes)
            ],
            "probes": sum(map(len, selected)),
        }
        for index, h in enumerate((5, 20)):
            stats = {
                "regret": None,
                "spread": None,
                "gain_over_base": None,
                "near_best": None,
                "adapter_gains": None,
            }
            if selected:
                scores = np.concatenate(returns)[:, index]
                if not np.isfinite(scores).all():
                    raise FloatingPointError("nonfinite branch return")
                options = scores[:, 1:]
                actual = scores[np.arange(len(scores)), np.concatenate(selected)]
                gap = options.max(1) - actual
                stats = {
                    "regret": float(gap.mean()),
                    "spread": float(np.ptp(options, axis=1).mean()),
                    "gain_over_base": float((actual - scores[:, 0]).mean()),
                    "near_best": float((gap <= 1e-4).mean()),
                    "adapter_gains": (options - scores[:, :1]).mean(0).tolist(),
                }
            row.update({f"{k}_{h}": v for k, v in stats.items()})
        return row

    return race
