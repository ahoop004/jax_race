from typing import NamedTuple

import jax
import jax.numpy as j
import numpy as np
import pytest

from jax_race.policy import initialize
from jax_race.section_scoring import COLLISION, RUNNING, SUCCESS
from jax_race.sections import RESET_FAILED
from jax_race.study_eval import runner


class Sim(NamedTuple):
    frenet_states: jax.Array
    cartesian_states: jax.Array


class State(NamedTuple):
    sim: Sim
    tick: jax.Array
    target: jax.Array
    progress: jax.Array
    reason: jax.Array

    @property
    def score(self):
        return self

    @property
    def reference_s(self):
        return 0.18

    @property
    def elapsed(self):
        return self.tick * 0.05

    @property
    def arrival(self):
        return self.elapsed - 0.01


class Trial:
    dt = 0.05
    lap = 20.0
    sections = (
        {"start_m": 19.0, "length_m": 1.0, "skill": "A"},
        {"start_m": 0.0, "length_m": 0.4, "skill": "R"},
        {"start_m": 0.5, "length_m": 1.0, "skill": "B"},
    )
    initial_reason = RUNNING

    def reset(self, key, index=0):
        sim = Sim(j.array([[19.5]]), j.array([[0.0, 0.0, 0.0, 4.0]]))
        return j.zeros(110), State(
            sim,
            j.int32(0),
            j.int32(2 + 5 * index),
            jax.random.uniform(key) / 10,
            j.int32(self.initial_reason),
        )

    def step(self, key, state, control):
        # Deliberately keep advancing after done, so the runner must mask lanes.
        tick = state.tick + 1
        done = tick == state.target
        reason = j.where(done, j.where(tick == 2, SUCCESS, COLLISION), RUNNING)
        sim = state.sim._replace(frenet_states=state.sim.frenet_states + 0.2)
        progress = state.progress + jax.random.uniform(key) / 10
        return (
            j.ones(110),
            State(sim, tick, state.target, progress, reason),
            control[0],
            done,
        )


def test_paired_routes_frozen_finished_lanes_and_partial_batches():
    p = initialize(jax.random.key(11), width=8, obs_dim=110)
    p["manager"]["b3"] = j.array([0.0, 0.0, 0.0, 100.0, 0.0, 0.0])
    run = runner(Trial(), [0, 1, 0], 42, 0, batch_size=2)
    base = run(p)
    np.testing.assert_array_equal(base["reason"], [SUCCESS, COLLISION, SUCCESS])
    np.testing.assert_array_equal(base["decisions"], [2, 7, 2])
    np.testing.assert_array_equal(base["success"], [1, 0, 1])
    np.testing.assert_allclose(base["seconds"], [0.09, -1, 0.09])
    np.testing.assert_allclose(base["pace"], [2, 0, 2])
    assert base["progress"][0] != base["progress"][2]
    subset = runner(Trial(), [0, 0], 42, 0)(p)
    np.testing.assert_array_equal(subset["progress"], base["progress"][[0, 2]])
    for route, idx in ((0, 0), (4, 4), ("selector", 3)):
        outcome = run(p, route)
        np.testing.assert_array_equal(outcome["usage"][:, idx], base["decisions"])
        np.testing.assert_array_equal(outcome["progress"], base["progress"])
    geo = run(p, "geometry")
    # Upcoming R across the seam takes priority over current A, then B at tick 5.
    np.testing.assert_array_equal(geo["usage"][1], [0, 0, 2, 0, 0, 5])
    random = run(p, "random")
    full = runner(Trial(), [0, 1, 0], 42, "random")(p)
    for field in full:
        np.testing.assert_allclose(random[field], full[field])
    np.testing.assert_array_equal(random["usage"].sum(-1), base["decisions"])


def test_lap_times_geometry_fallback_and_invalid_actions():
    p = initialize(jax.random.key(11), width=8, obs_dim=110)
    run = runner(Trial(), 2, 42, "geometry", sections=[])
    lap = run(p)
    np.testing.assert_allclose(lap["seconds"], [0.1, 0.1])
    np.testing.assert_allclose(lap["pace"], [1.8, 1.8])
    np.testing.assert_array_equal(lap["usage"][:, 0], [2, 2])
    with pytest.raises(ValueError, match="route"):
        run(p, 6)
    p["base"]["b3"] = j.full(2, j.nan)
    with pytest.raises(RuntimeError, match="Invalid"):
        run(p)


def test_invalid_trials_rejected():
    task = Trial()
    for ids in ([], [-1], [3], 0):
        with pytest.raises(ValueError):
            runner(task, ids, 42, 0)
    task.initial_reason = RESET_FAILED
    with pytest.raises(RuntimeError, match="rolling start"):
        runner(task, [0], 42, 0)
