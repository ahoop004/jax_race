"""Balanced, stateful groups of vectorized single-track simulators."""

import json
import math
from pathlib import Path

import chex
import jax
import jax.numpy as jnp
import numpy as np
import yaml

from .env import batched, simulator
from .maps import convert
from .ppo import collector

MANIFEST = Path(__file__).resolve().parents[1] / "configs" / "tracks_v1.json"


def inventory():
    rows = json.loads(MANIFEST.read_text())["train"]
    if (
        len({r["map_id"] for r in rows}) != 16
        or len({r["geometry_sha256"] for r in rows}) != 16
        or len(rows) != 16
    ):
        raise ValueError("expected 16 unique tracks and geometries")
    return rows


def check_map(data, name):
    path = data / name
    spec = json.loads((path / "meta.json").read_text())
    if spec["split"] != "train" or name != "jr_" + spec["map_id"]:
        raise ValueError(f"expected training map {name}")
    config = yaml.safe_load((path / (name + ".yaml")).read_text())
    if config["origin"][2] != 0:
        raise ValueError(f"rotated raster {name}")
    for file in (config["image"], name + "_centerline.csv"):
        if not (path / file).is_file():
            raise FileNotFoundError(path / file)
    return spec["length_m"]


def prepare(skills, data):
    source = json.loads((skills / "behavioral_sections.json").read_text())["maps"]
    maps = {m["map_id"]: m for m in source}
    for entry in inventory():
        row = maps[entry["map_id"]]
        name = "jr_" + row["map_id"]
        if (
            row["split"] != "train"
            or row["geometry_sha256"] != entry["geometry_sha256"]
        ):
            raise ValueError(f"split or geometry mismatch: {name}")
        if not (data / name).exists():
            convert(skills, row, data)
        if not math.isclose(check_map(data, name), row["length_m"], rel_tol=0.002):
            raise ValueError(f"length mismatch: {name}")
    print("Verified 16 training tracks")


def schedule(size, active, updates, seed):
    if not 0 < active <= size or size % active or updates * active % size:
        raise ValueError("balanced schedule requires complete cycles")
    rng = np.random.default_rng(seed)
    for _ in range(updates * active // size):
        yield from rng.permutation(size).reshape(-1, active)


@jax.jit
def merge(parts):
    # Each collector has already bootstrapped GAE along its own time axis.
    traj = jax.tree.map(lambda *a: jnp.concatenate(a, axis=1), *parts)
    counts = jnp.stack([lo["valid"].sum() for lo, _ in parts])
    return traj, counts


class TrackGroup:
    def __init__(self, data, name, width, key, macros=6, limit=4000, routing="base"):
        length = check_map(data, name)
        env = simulator(data, name, limit)
        if not math.isclose(env.track.length, length, rel_tol=0.002):
            raise ValueError(f"simulator length mismatch: {name}")
        init, roll = jax.random.split(key)
        obs, state = batched(env)[0](jax.random.split(init, width))
        # Reset uses a weak integer literal, while step emits explicit int32.
        # Match the step dtype to avoid compiling every collector twice.
        state = state.replace(num_laps=state.num_laps.astype(jnp.int32))
        self.carry = (roll, obs, state)
        self.collect = collector(env, routing, None, macros)
        self.first = True

    def rollout(self, p, epsilon=0.0):
        if self.first:
            # Upstream jax_pf has a global trace guard shared between rasters.
            chex.clear_trace_counter()
            self.first = False
        self.carry, traj = self.collect(p, self.carry, epsilon)
        return traj


def collect_groups(groups, indices, p, *args):
    # No device sync between groups, and no PPO update until all have collected.
    return merge(tuple(groups[i].rollout(p, *args) for i in indices))
