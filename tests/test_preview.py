from typing import NamedTuple

import jax
import jax.numpy as j
import numpy as np
import pytest

from jax_race.preview import NO_PROGRESS, TIME_LIMIT, FullLapEnv, LapState, lap_reward
from jax_race.section_scoring import BOUNDARY, COLLISION, RUNNING, SUCCESS, TIMEOUT
from jax_race.sections import Profile


def test_preview_order_and_wrap():
    profile = Profile([[0.0, -0.2, 2.0, 4.0], [2.0, 0.2, 4.0, 4.0]], 4.0, 8.0)
    offsets = np.arange(1, 21) * 0.5
    expected = np.interp((3.5 + offsets) % 4.0, [0, 2, 4], [-0.2, 0.2, -0.2])
    actual = jax.jit(profile.preview)(3.5)
    np.testing.assert_allclose(actual[:20], expected, atol=1e-7)
    np.testing.assert_allclose(actual[20:], 3.0 + 5.0 * expected, atol=1e-7)


def test_v4_reward():
    reasons = j.array(
        [RUNNING, SUCCESS, COLLISION, BOUNDARY, TIMEOUT, NO_PROGRESS, TIME_LIMIT]
    )
    r = jax.jit(lap_reward)(-0.01, 0.05, 10.0, 0.05, reasons)
    shaping = (-0.02 - 0.75 * 0.05) / 20.0
    np.testing.assert_allclose(r, shaping + j.array([0, 2.75, -2, -2, -1, -1, 0]))
    assert float(lap_reward(0.0, 0.05, 10.0, 20.0, SUCCESS)) == pytest.approx(
        2.25 - 0.75 * 0.05 / 20
    )


class Sim(NamedTuple):
    step: int
    cartesian_states: jax.Array
    frenet_states: jax.Array
    collisions: jax.Array


def test_signed_lap_from_arbitrary_start():
    # Isolate the environmental transitions from the upstream vehicle model.
    task = object.__new__(FullLapEnv)
    task.profile = Profile([[0, 0, 3, 4], [20, 0, 3, 4]], 40.0, 8.0)
    task.lap, task.dt, task.deadline_s, task.scale = 40.0, 0.05, 50.0, 1.0
    task.training = True
    task.observe = lambda sim: sim.frenet_states[0]
    task._advance = lambda key, old, proposed: proposed

    def sim(s, x, step=1, crashed=False):
        return Sim(
            step,
            j.array([[x, 0.0, 0.0, 2.0]]),
            j.array([[s, 0.0, 0.0]]),
            j.array([crashed]),
        )

    base = sim(39.95, 0.0, 0)
    state = LapState(
        base,
        39.95,
        base.cartesian_states[0],
        0.0,
        0.0,
        10.0,
        39.95 / 4,
        0.0,
        0.0,
        0.0,
        RUNNING,
    )
    _, ahead, _, done = task.step(None, state, sim(0.05, 0.1))
    assert not done and float(ahead.distance) == pytest.approx(0.1, abs=1e-5)
    _, back, reward, _ = task.step(None, ahead, sim(39.95, 0.0, 2))
    assert reward < 0 and float(back.distance) == pytest.approx(0.0, abs=1e-5)
    _, jump, _, _ = task.step(None, state, sim(10.0, 0.1))
    assert jump.distance == 0
    _, stalled, _, _ = task.step(None, state, sim(39.95, 0.0, 100))
    assert stalled.reason == NO_PROGRESS
    task.training = False
    _, _, _, done = task.step(None, state, sim(39.95, 0.0, 100))
    assert not done
    _, timeout, _, _ = task.step(None, state, sim(39.95, 0.0, 1000))
    assert timeout.timeout
    last = state._replace(distance=39.95, clock=(39.95 + 39.95) / 4)
    _, success, _, done = task.step(None, last, sim(0.0, 0.1, 1000))
    assert done and success.success and success.progress == 1.0
    assert float(success.clock - state.clock) == pytest.approx(10.0)
    _, crash, _, _ = task.step(None, last, sim(0.0, 0.1, 1000, True))
    assert crash.collision and not crash.success
    _, frozen, reward, done = task.step(None, success, sim(0.1, 0.2, 1001))
    assert done and reward == 0 and frozen.elapsed == success.elapsed
