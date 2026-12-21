import os
from pathlib import Path

import chex
import jax
import jax.numpy as jnp
import numpy as np


def simulator(root: Path, name, limit):
    # jax_pf uses a one-trace Chex guard. A different raster shape requires a new trace.
    chex.clear_trace_counter()
    os.environ["F1TENTH_GYM_JAX_MAP_DIR"] = str(root.resolve())
    from f1tenth_gym_jax.envs import F110Env
    from f1tenth_gym_jax.envs.utils import Param

    env = F110Env(
        num_agents=1,
        params=Param(
            map_name=name,
            model="st",
            integrator="rk4",
            timestep=0.01,
            timestep_ratio=5,
            num_beams=64,
            produce_scans=True,
            collision_on=True,
            observe_others=False,
            max_range=10.0,
            v_max=8.0,
            v_min=0.0,
            reward_type="progress+time+alive",
            longitudinal_action_type="acceleration",
            steering_action_type="steeringvelocity",
            max_steps=limit,
        ),
    )
    point, direction = _winding_point(env.track)
    env.winding_point = jnp.asarray(point, dtype=jnp.float32)
    env.winding_direction = jnp.float32(direction)
    return env


def _winding_point(track):
    # Upstream guesses winding point from initial curvature, often zero on straight starts.
    # Use an interior point of the polygon with verified unit winding.
    xy = np.column_stack((track.xs, track.ys))
    tang = xy[1:] - xy[:-1]

    def winding(p):
        a, b = xy[:-1] - p, xy[1:] - p
        return np.arctan2(
            a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1)
        ).sum() / (2 * np.pi)

    for i in np.linspace(0, len(tang) - 1, 100, dtype=int):
        normal = tang[i, ::-1] * [-1, 1] / np.linalg.norm(tang[i])
        for sign in (1, -1):
            p = xy[i] + sign * normal * 7
            w = winding(p)
            if abs(abs(w) - 1) < 1e-4 and np.min(np.linalg.norm(xy - p, axis=1)) > 3:
                return p, np.sign(w)

    # Tight tracks may have no point 3 m away. Use the deepest occupied
    # infield pixel, never the road or the exterior. V4 rasters are unrotated.
    from scipy.ndimage import binary_fill_holes, distance_transform_edt

    free = np.asarray(track.occ_map) > 128
    infield = binary_fill_holes(free) & ~free
    if infield.any() and track.oyaw == 0:
        y, x = np.unravel_index(distance_transform_edt(infield).argmax(), free.shape)
        p = (np.array([x, y]) + 0.5) * track.resolution + [track.ox, track.oy]
        w = winding(p)
        if abs(abs(w) - 1) < 1e-4:
            return p, np.sign(w)
    raise ValueError("No safe winding point found")


def observe(obs):
    return obs["agent_0"][..., 1:] / jnp.array(
        [3.0, np.pi, 0.42, 8.0, 10.0, 1.0] + [10.0] * 64
    )


def batched(env):
    def reset(key):
        obs, state = env.reset(key)
        return observe(obs), state

    def step(key, state, action):
        obs, s, r, d, _ = env.step_env(
            key,
            state,
            {"agent_0": action * jnp.array([env.params.sv_max, env.params.a_max])},
        )
        return observe(obs), s, r["agent_0"], d["agent_0"]

    return jax.vmap(reset), jax.vmap(step)
