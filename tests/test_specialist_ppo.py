from typing import NamedTuple

import jax
import jax.numpy as j
import numpy as np
import pytest

from jax_race.policy import initialize
from jax_race.sections import RESET_FAILED
from jax_race.specialist_ppo import action, build_collector, build_update


class Status(NamedTuple):
    reason: jax.Array


class State(NamedTuple):
    score: Status
    tick: jax.Array

    @property
    def reason(self):
        return self.score.reason


class TwoSteps:
    sections = tuple({"skill": skill} for skill in "ABSTR")

    def reset(self, key, index=0):
        return j.ones(110) * (1 + index), State(Status(j.int32(0)), j.int32(0))

    def step(self, key, state, control):
        tick = state.tick + 1
        return j.ones(110) * tick, State(state.score, tick), control[0], tick == 2


def same(tree1, tree2):
    return all(
        np.array_equal(a, b)
        for a, b in zip(jax.tree.leaves(tree1), jax.tree.leaves(tree2), strict=True)
    )


@pytest.mark.parametrize("route", [0, 4])
def test_isolated_update_and_exact_budget(route):
    key = jax.random.key(42)
    p = initialize(key, width=12, obs_dim=110)
    assert action(p, j.ones((3, 110)), route).shape == (3, 2)
    start, collect = build_collector(TwoSteps(), route, 2, 4, [3, 3] if route else None)
    carry, batch, metrics = collect(p, start(key), 5)
    assert metrics["decisions"] == 5 and metrics["episodes"] == 2
    assert not metrics["reset_failed"]
    np.testing.assert_array_equal(carry[-1].tick, [1, 0])
    np.testing.assert_array_equal(batch["valid"], [[1, 1], [1, 1], [1, 0], [0, 0]])
    np.testing.assert_array_equal(batch["adv"][1], batch["r"][1] - batch["v"][1])
    assert (batch["adv"][~batch["valid"]] == 0).all()
    opt, update = build_update(p, route, 1e-4, 2, 2)
    new, opt, loss = update(p, opt, batch, key)
    assert j.isfinite(loss) and not same(new["ll"], p["ll"])
    assert same(new["base"], p["base"]) == (route > 0)
    assert same(new["manager"], p["manager"]) and same(new["hl"], p["hl"])
    for i in range(5):
        assert same(
            jax.tree.map(lambda x, i=i: x[i], p["bank"]),
            jax.tree.map(lambda x, i=i: x[i], new["bank"]),
        ) == (i + 1 != route)

    # Even Adam momentum from a successful step cannot alter empty updates.
    _, empty, _ = collect(new, carry, 0)
    unchanged, opt2, loss = update(new, opt, empty, key)
    assert same((new, opt), (unchanged, opt2)) and loss == 0


def test_invalid_resets_excluded():
    task = TwoSteps()
    key = jax.random.key(11)
    with pytest.raises(ValueError, match="eligible"):
        build_collector(task, 3, 1, 1, [0, 2])
    task.reset = lambda *_: (
        j.full((110,), j.nan),
        State(Status(j.int32(RESET_FAILED)), j.int32(0)),
    )
    start, collect = build_collector(task, 1, 1, 3)
    p = initialize(key, width=8, obs_dim=110)
    _, batch, metrics = collect(p, start(key), 3)
    assert metrics["decisions"] == 0 and metrics["reset_failed"] > 0
    assert not batch["valid"].any() and j.isfinite(batch["adv"]).all()
