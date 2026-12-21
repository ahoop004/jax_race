import jax
import jax.numpy as j
import numpy as np
import optax
import pytest

from jax_race.policy import MODES, initialize, optimizer
from jax_race.run import load
from jax_race.study_state import RESUME, atomic_weights, read_state, write_state


def assert_same(a, b):
    assert jax.tree.structure(a) == jax.tree.structure(b)
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        if jax.dtypes.issubdtype(x.dtype, jax.dtypes.prng_key):
            x, y = jax.random.key_data(x), jax.random.key_data(y)
        np.testing.assert_array_equal(x, y)


def test_resume_preserves_rng_simulator_and_adam(tmp_path):
    key = jax.random.key(5)
    p0 = initialize(key, width=8, obs_dim=110)
    tx = optimizer(p0, MODES["selector"], 0.001)
    opt0 = tx.init(p0)

    def advance(params, opt, key):
        grad = jax.tree.map(lambda x: jax.random.uniform(key, x.shape), params)
        updates, opt = tx.update(grad, opt, params)
        return optax.apply_updates(params, updates), opt

    def start(name):
        return key, j.zeros((2, 110)), {"step": j.zeros(2, j.int32)}

    assert read_state(tmp_path, "stage", p0, opt0, start) is None
    p, opt = advance(p0, opt0, key)
    carries = {
        name: (
            jax.random.fold_in(key, i),
            j.full((2, 110), float(i)),
            {"step": j.array([i, i + 1])},
        )
        for i, name in enumerate(("a", "b"), 1)
    }
    history, best = [{"u": 1, "seconds": None}], {"success": 0.9}
    write_state(tmp_path, "stage", 1, p, opt, carries, history, best)
    n, q, opt2, slots, h, b = read_state(tmp_path, "stage", p0, opt0, start)
    assert (n, h, b) == (1, history, best)
    assert_same((p, opt, carries), (q, opt2, slots))
    assert_same(advance(p, opt, carries["b"][0]), advance(q, opt2, slots["b"][0]))

    with pytest.raises(ValueError, match="protocol"):
        read_state(tmp_path, "other", p0, opt0, start)
    path = tmp_path / RESUME
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="checksum"):
        read_state(tmp_path, "stage", p0, opt0, start)


def test_weights_replay_is_immutable(tmp_path):
    path = tmp_path / "best"
    p = initialize(jax.random.key(42), obs_dim=110)
    meta = {"obs_dim": 110, "step": 42}
    atomic_weights(path, p, meta)
    atomic_weights(path, p, meta)
    with pytest.raises(FileExistsError):
        atomic_weights(path, p, dict(meta, step=43))
    assert_same(load(path)[0], p)
    assert load(path)[1]["step"] == 42
