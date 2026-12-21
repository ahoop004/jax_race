from typing import NamedTuple

import jax
import jax.numpy as j
import numpy as np

from jax_race.manager_ppo import build_collector, build_update
from jax_race.policy import initialize, net
from jax_race.ppo import GAMMA, LAM
from jax_race.sections import RESET_FAILED
from jax_race.specialist_ppo import action


class State(NamedTuple):
    reason: jax.Array
    tick: jax.Array


class Lap:
    def reset(self, key):
        return j.ones(110), State(j.int32(0), j.int32(0))

    def step(self, key, state, control):
        t = state.tick + 1
        return j.ones(110) * (t + 1), State(state.reason, t), t.astype(float), t == 7


def same(a, b):
    return all(
        np.array_equal(x, y)
        for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True)
    )


def test_terminal_resets_partial_budget_and_duration_gae():
    key = jax.random.key(42)
    p = initialize(key, width=12, obs_dim=110)
    start, collect = build_collector(Lap(), 2, 9)
    carry, b, m = collect(p, start(key), 17)
    assert m["decisions"] == 17 and m["episodes"] == 2 and m["reset_failed"] == 0
    np.testing.assert_allclose(m["reward"], (2 * 28 + 3 + 1) / 17)
    np.testing.assert_array_equal(carry[-1].tick, [2, 1])
    np.testing.assert_array_equal(b["valid"], b["duration"] > 0)
    np.testing.assert_array_equal(b["duration"][b["valid"]], [5, 5, 2, 2, 1, 2])
    np.testing.assert_array_equal(b["x"][b["valid"]][:, 0], [1, 1, 6, 6, 1, 1])
    assert (b["adv"][~b["valid"]] == 0).all()
    r = sum((t + 1) * GAMMA**t for t in range(5))
    np.testing.assert_allclose(b["r"][4], r, rtol=1e-6)
    terminal = 6 + GAMMA * 7 - b["v"][6]
    np.testing.assert_allclose(b["adv"][6], terminal)
    first = r + GAMMA**5 * b["v"][6] - b["v"][4] + (GAMMA * LAM) ** 5 * terminal
    np.testing.assert_allclose(b["adv"][4], first, rtol=1e-6)
    bootstrap = net(p["hl"], carry[1])[0, 0]
    last = 1 + 2 * GAMMA + GAMMA**2 * bootstrap - b["v"][8, 0]
    np.testing.assert_allclose(b["adv"][8, 0], last, rtol=1e-6)

    # Two lanes reach the next terminal on distinct ticks in the next rollout.
    _, b, m = collect(p, carry, 18)
    assert m["decisions"] == 18 and m["episodes"] == 2
    np.testing.assert_array_equal(b["duration"][b["done"]], [5, 1])


def test_frozen_drivers_and_masked_minibatches():
    class Driving(Lap):
        def step(self, key, state, control):
            x, state, _, done = super().step(key, state, control)
            return x, state, control[0], done

    key = jax.random.key(11)
    p = initialize(key, width=12, obs_dim=110)
    p["bank"] = tuple((a, j.ones_like(b) * 0.2) for a, b in p["bank"])
    start, collect = build_collector(Driving(), 8, 20)
    carry, b, m = collect(p, start(key), 160)
    assert m["decisions"] == 160 and not m["reset_failed"]
    z = b["z"][4]
    assert ((z >= 0) & (z <= 5)).all()
    x = b["x"][4]
    expected = sum(GAMMA**t * action(p, x + t, z)[:, 0] for t in range(5))
    np.testing.assert_allclose(b["r"][4], expected, atol=1e-6)
    opt, update = build_update(p, 1e-4, 2, 2)
    new, opt, loss = update(p, opt, b, key)
    assert j.isfinite(loss)
    for name in p:
        assert same(p[name], new[name]) == (name not in {"manager", "hl"})
    _, empty, _ = collect(new, carry, 0)
    unchanged, opt2, loss = update(new, opt, empty, key)
    assert same((new, opt), (unchanged, opt2)) and loss == 0


def test_failed_start_excluded():
    task = Lap()
    task.reset = lambda key: (
        j.full((110,), j.nan),
        State(j.int32(RESET_FAILED), j.int32(0)),
    )
    key = jax.random.key(5)
    p = initialize(key, width=8, obs_dim=110)
    start, collect = build_collector(task, 2, 3)
    _, b, m = collect(p, start(key), 6)
    assert m["decisions"] == 0 and m["reset_failed"] > 0
    assert not b["valid"].any() and j.isfinite(b["adv"]).all()
