from types import SimpleNamespace

import jax
import jax.numpy as j
import numpy as np
from flax import struct

from jax_race.counterfactual import evaluate
from jax_race.policy import initialize, net
from jax_race.ppo import route
from jax_race.specialization import (
    joint_optimizer,
    log_probability,
    orthogonality,
    probabilities,
    schedule_coefficients,
)


def test_schedule_and_active_likelihood():
    assert schedule_coefficients("J0", 0.3) == (0, 0)
    assert schedule_coefficients("J3", 0) == (0.3, 0)
    assert schedule_coefficients("J1", 0.5) == (0, 0)
    assert schedule_coefficients("J2", 0.5) == (0, 0.001)
    p = initialize(jax.random.key(42))
    p["manager"]["b3"] = j.array([100.0, -3.0, -1.0, 0.0, 3.0, 1.0])
    x = j.zeros((128, 70))
    z, old = route(p, x, None, jax.random.key(9), None, 1, "anonymous", False, 0.3)
    assert z.min() > 0 and len(np.unique(z)) == 5
    dist = probabilities(net(p["manager"], x), j.full((128, 1), 0.3))
    np.testing.assert_allclose(j.exp(log_probability(dist, z) - old), 1.0, atol=1e-6)
    assert dist.min() >= 0.06 and dist.max() > 0.5


def test_orthogonality_and_adam_freeze():
    eye = j.eye(5)[:, :, None]
    b = j.ones((5, 1, 1))
    used = j.arange(5) == 0
    assert orthogonality(((eye, b),), used) == 0
    assert np.isclose(orthogonality(((j.ones_like(eye), b),), used), 1.0)
    p = {"base": j.ones(1), "bank": ((eye + 0.2, b),)}
    grad = jax.grad(orthogonality)(p["bank"], used)
    assert j.any(grad[0][0][0] != 0) and j.all(grad[0][0][1:] == 0)
    tx = joint_optimizer(0.01)
    _, s = tx.update(p, tx.init(p), p, ~used)
    updates, new = tx.update(p, s, p, used)
    for v, w in zip(jax.tree.leaves(s[1]), jax.tree.leaves(new[1])):
        np.testing.assert_array_equal(v[1:], w[1:])
    assert j.all(updates["bank"][0][0][1:] == 0)


@struct.dataclass
class State:
    num_laps: object
    collisions: object
    frenet_states: object
    t: object


class Race:
    params = SimpleNamespace(
        max_steps=25, sv_max=1.0, a_max=1.0, timestep=0.01, timestep_ratio=5
    )
    track = SimpleNamespace(length=100.0)

    def reset(self, key):
        return {"agent_0": j.ones(71)}, State(
            j.zeros(1, int), j.zeros(1, bool), j.zeros((1, 1)), j.array(0)
        )

    def step_env(self, key, s, action):
        x = action["agent_0"][0]
        return (
            {"agent_0": jax.random.uniform(key, (71,))},
            s.replace(t=s.t + 1, frenet_states=s.frenet_states + 1 + x),
            {"agent_0": x},
            {"agent_0": s.t == 6},
            {},
        )


def test_probes_are_passive_and_mask_terminal_padding():
    race = evaluate(Race(), 4)
    p = initialize(jax.random.key(7))
    tied = race(p, True)
    assert tied["probes"] == 4 and tied["regret_20"] == 0 and tied["spread_5"] == 0
    p["bank"] = tuple(
        (a, jax.random.normal(jax.random.key(i), b.shape))
        for i, (a, b) in enumerate(p["bank"])
    )
    actual = race(p, True)
    control = race(p, True, False)
    assert actual["ticks"] == control["ticks"] and sum(actual["ticks"]) == 28
    assert actual["progress"] == control["progress"]
    assert actual["spread_5"] > 0 and actual["regret_20"] >= 0
