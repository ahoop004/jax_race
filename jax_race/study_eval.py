"""Paired fixed-start trials for the behavioral study, including isolated adapters."""

from collections import Counter
from numbers import Integral

import chex
import jax
import jax.numpy as j
import numpy as np

from .maps import SKILLS
from .policy import K, N, net
from .section_scoring import RUNNING, SUCCESS
from .sections import RESET_FAILED
from .specialist_ppo import _choose, action

ROUTERS = ("selector", "random", "geometry")
_lane_keys = jax.vmap(jax.random.fold_in, (None, 0))


def _code(route):
    if isinstance(route, Integral) and not isinstance(route, bool) and 0 <= route < N:
        return int(route)
    if route in ROUTERS:
        return N + ROUTERS.index(route)
    raise ValueError(f"Unknown study route: {route}")


def _geometry(task, sections):
    """Privileged annotation control over the next macro at current speed."""
    if not sections:
        return lambda state, shape: j.zeros(shape, j.int32)

    starts = j.array([t["start_m"] for t in sections])
    lengths = j.array([t["length_m"] for t in sections])
    skills = j.array([SKILLS.index(t["skill"]) + 1 for t in sections], j.int32)
    scale = getattr(task, "scale", 1.0)
    lap = task.lap * scale

    def choose(state, shape):
        s = state.sim.frenet_states[:, 0, 0, None] * scale
        reach = state.sim.cartesian_states[:, 0, 3, None] * (scale * task.dt * K)
        inside = (s - starts) % lap < lengths
        ahead = (starts - s) % lap <= reach
        # Numeric skill order gives R > T > S > B > A, with 0 for unlabelled road.
        return j.max(j.where(inside | ahead, skills, 0), axis=-1)

    return choose


def runner(task, ids, seed, route, sections=None, batch_size=16):
    """Cache paired resets, then call run(params[, route_override]) for each policy.

    ids is an ordered sequence of section indices (repetitions allowed) or a
    positive lap start count. Seed and global lane index determine the spawn
    and scan keys independently of route, batch width and episode duration.
    Section keys follow the local section ID and replicate, so a skill-only
    panel gets exactly the same starts as its subset of the transfer matrix.
    """
    _code(route)
    section = not isinstance(ids, Integral)
    if section:
        ids = np.asarray(ids)
        if (
            ids.ndim != 1
            or ids.dtype.kind not in "iu"
            or np.any(ids < 0)
            or np.any(ids >= len(task.sections))
        ):
            raise ValueError("Invalid section indices")
    count = len(ids) if section else int(ids)
    if (
        count < 1
        or isinstance(ids, bool)
        or not isinstance(batch_size, Integral)
        or batch_size < 1
    ):
        raise ValueError("Expected positive trial count and batch size")
    width = min(count, int(batch_size))
    lane_ids = np.arange(count, dtype=np.int32)
    if section:
        repeats = Counter()
        for pos, index in enumerate(ids):
            lane_ids[pos] = index + len(task.sections) * repeats[index]
            repeats[index] += 1
    geometry = _geometry(
        task, getattr(task, "sections", ()) if sections is None else sections
    )
    key, init = jax.random.split(jax.random.key(seed))
    reset = jax.jit(jax.vmap(task.reset))
    batches = []
    chex.clear_trace_counter()
    for offset in range(0, count, width):
        # Repeat the last valid slot for a static shape. Drop its padding on return.
        positions = np.minimum(np.arange(width, dtype=np.int32) + offset, count - 1)
        lanes = lane_ids[positions]
        keys = _lane_keys(init, lanes)
        x, state = (
            reset(keys, j.asarray(ids[positions], j.int32)) if section else reset(keys)
        )
        reason = (state.score if section else state).reason
        if np.any(reason != RUNNING) or not np.isfinite(x).all():
            raise RuntimeError(f"Invalid rolling start in batch {offset}")
        batches.append((lanes, x, state))

    @jax.jit
    def evaluate(params, code, lanes, x, state):
        def tick(carry):
            time, rng, obs, sim, active, z, usage, valid = carry
            rng, noise = jax.random.split(rng)

            def route_now():
                routes = (
                    lambda: j.full(width, code, j.int32),
                    lambda: j.argmax(net(params["manager"], obs), axis=1).astype(
                        j.int32
                    ),
                    lambda: jax.vmap(lambda k: jax.random.randint(k, (), 0, N))(
                        _lane_keys(jax.random.fold_in(noise, N), lanes)
                    ),
                    lambda: geometry(sim, (width,)),
                )
                return jax.lax.switch(j.maximum(0, code - N + 1), routes)

            z = jax.lax.cond(time % K == 0, route_now, lambda: z)
            usage += active[:, None] * jax.nn.one_hot(z, N, dtype=j.int32)
            u = action(params, obs, z)
            nx, ns, reward, done = jax.vmap(task.step)(_lane_keys(noise, lanes), sim, u)
            nx, ns = _choose(active, (nx, ns), (obs, sim))
            finite = (
                j.all(j.isfinite(u), -1)
                & j.all(j.isfinite(nx), -1)
                & j.isfinite(reward)
            )
            return (
                time + 1,
                rng,
                nx,
                ns,
                active & ~done,
                z,
                usage,
                valid & (~active | finite),
            )

        initial = (
            j.int32(0),
            key,
            x,
            state,
            j.ones(width, bool),
            j.zeros(width, j.int32),
            j.zeros((width, N), j.int32),
            j.ones(width, bool),
        )
        _, _, _, end, alive, _, usage, valid = jax.lax.while_loop(
            lambda c: j.any(c[4]) & (c[0] < 8000), tick, initial
        )
        result = end.score if section else end
        ok = result.reason == SUCCESS
        seconds = j.where(ok, result.arrival if section else result.elapsed, -1.0)
        return {
            "success": ok.astype(j.int32),
            "progress": result.progress,
            "seconds": seconds,
            "pace": j.where(ok, end.reference_s / seconds, 0.0),
            "reason": result.reason,
            "decisions": usage.sum(-1),
            "usage": usage,
            "valid": valid & ~alive,
        }

    def run(p, route_override=None):
        code = _code(route if route_override is None else route_override)
        chex.clear_trace_counter()
        results = [jax.device_get(evaluate(p, j.int32(code), *b)) for b in batches]
        values = {
            k: np.concatenate([r[k] for r in results])[:count] for k in results[0]
        }
        ok = values["success"] == 1
        if (
            not values.pop("valid").all()
            or np.isin(values["reason"], (RUNNING, RESET_FAILED)).any()
            or not all(np.isfinite(v).all() for v in values.values())
            or np.any(values["seconds"][ok] <= 0)
            or np.any(values["pace"][ok] <= 0)
        ):
            raise RuntimeError("Invalid or incomplete evaluation")
        return values

    return run
