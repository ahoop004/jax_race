"""Behavioral PPO full laps with the same geometric preview as specialists."""

from typing import NamedTuple

import jax
import jax.numpy as j

from .behavior_data import load_map
from .section_scoring import (
    BOUNDARY,
    COLLISION,
    RUNNING,
    SUCCESS,
    TIMEOUT,
    signed_delta,
)
from .sections import REASONS as SECTION_REASONS
from .sections import RESET_FAILED, RollingTask

NO_PROGRESS, TIME_LIMIT = len(SECTION_REASONS), len(SECTION_REASONS) + 1
REASONS = (*SECTION_REASONS, "no_progress", "time_limit")
OBS_DIM = 110


class LapState(NamedTuple):
    sim: object
    spawn_s: jax.Array
    anchor: jax.Array
    distance: jax.Array
    progress: jax.Array
    reference_s: jax.Array
    clock: jax.Array
    elapsed: jax.Array
    checkpoint_m: jax.Array
    checkpoint_s: jax.Array
    reason: jax.Array

    @property
    def success(self):
        return self.reason == SUCCESS

    @property
    def collision(self):
        return self.reason == COLLISION

    @property
    def timeout(self):
        return (
            (self.reason == TIMEOUT)
            | (self.reason == NO_PROGRESS)
            | (self.reason == TIME_LIMIT)
        )


def lap_reward(earned, dt, reference_s, elapsed, reason):
    """V4 reference traversal seconds earned minus time, plus one terminal payout."""
    pace = j.clip(reference_s / j.maximum(elapsed, dt), 0.0, 1.5)
    terminal = j.select(
        [
            reason == SUCCESS,
            (reason == COLLISION) | (reason == BOUNDARY),
            (reason == TIMEOUT) | (reason == NO_PROGRESS),
        ],
        [2.0 + 0.5 * pace, -2.0, -1.0],
        default=0.0,
    )
    return (2 * earned - 0.75 * dt) / j.sqrt(40 * reference_s) + terminal


class FullLapEnv(RollingTask):
    """One signed lap from the measured rolling start, independent of timing gates.

    Use identical reset and step keys across policies to pair their starts and
    scan noise. The 5 s stall rule applies only to training. No auto-reset.
    """

    limit = 8000

    def __init__(self, data, name, split):
        meta, _, rows = load_map(data, name)
        if meta["split"] != split:
            raise ValueError(f"{name} is outside split {split}")
        super().__init__(data, name, meta, rows, True, self.limit)
        self.training = split == "train"
        self.reference_s = self.profile.values[-1, 4]
        self.deadline_s = max(15.0, 5.0 * float(self.reference_s))

    def _spawn(self, key, _):
        u = jax.random.uniform(key, (3,))
        start = u[0] * self.profile.lap
        k, width, _, brake, _ = self.profile.at(start)
        lateral = 0.1 * (width - self.p.width) * (2 * u[1] - 1)
        heading = j.deg2rad(5.0) * (2 * u[2] - 1)
        sim, _, ok = self._pose(start, k, width, brake, 2.0, lateral, heading)
        return sim, sim.frenet_states[0, 0], ok

    def reset(self, key):
        sim, spawn, ok = self._rolling_start(key)
        reason = j.where(ok, RUNNING, RESET_FAILED).astype(j.int32)
        zero = j.float32(0)
        clock = self.profile.at(spawn * self.scale)[4]
        state = LapState(
            sim,
            spawn,
            sim.cartesian_states[0, :4],
            zero,
            zero,
            self.reference_s,
            clock,
            zero,
            zero,
            zero,
            reason,
        )
        return self.observe(sim), state

    def step(self, key, state, action):
        sim = self._advance(key, state.sim, action)
        s, ey, _ = sim.frenet_states[0]
        car = sim.cartesian_states[0, :4]
        elapsed = sim.step * self.dt
        # Keep the last trusted anchor after an implausible projection. This
        # avoids earning the same road twice after a jump to a nearby bend.
        motion = j.linalg.norm(car[:2] - state.anchor[:2])
        ds = signed_delta(s, (state.spawn_s + state.distance) % self.lap, self.lap)
        valid = (motion <= j.maximum(car[3], state.anchor[3]) * self.dt + 0.1) & (
            j.abs(ds) <= 2 * motion + 0.03
        )
        distance = j.minimum(self.lap, state.distance + j.where(valid, ds, 0.0))
        clock = self.profile.at((state.spawn_s + distance) * self.scale)[4]
        checkpoint = distance >= state.checkpoint_m + 0.5
        checkpoint_s = j.where(checkpoint, elapsed, state.checkpoint_s)
        stall = self.training & (elapsed - checkpoint_s + 1e-5 >= 5.0)
        width = self.profile.at(s * self.scale)[1]
        reason = j.select(
            [
                sim.collisions[0],
                j.abs(ey) > width / 2,
                distance >= self.lap,
                elapsed >= self.deadline_s,
                stall,
                sim.step >= self.limit,
            ],
            [COLLISION, BOUNDARY, SUCCESS, TIMEOUT, NO_PROGRESS, TIME_LIMIT],
            default=RUNNING,
        ).astype(j.int32)
        reward = lap_reward(
            clock - state.clock, self.dt, state.reference_s, elapsed, reason
        )
        next_state = LapState(
            sim,
            state.spawn_s,
            j.where(valid, car, state.anchor),
            distance,
            j.where(reason == SUCCESS, 1.0, j.clip(distance / self.lap, 0.0, 1.0)),
            state.reference_s,
            clock,
            elapsed,
            j.where(checkpoint, distance, state.checkpoint_m),
            checkpoint_s,
            reason,
        )
        active = state.reason == RUNNING
        next_state = jax.tree.map(lambda a, b: j.where(active, a, b), next_state, state)
        return (
            self.observe(next_state.sim),
            next_state,
            j.where(active, reward, 0.0),
            next_state.reason != RUNNING,
        )
