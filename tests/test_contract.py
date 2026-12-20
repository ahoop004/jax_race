import json

import jax
import jax.numpy as j
import numpy as np
import pytest

from jax_race.maps import lookup
from jax_race.policy import MODES, initialize, net, optimizer
from jax_race.ppo import GAMMA, LAM, gae, route
from jax_race.run import load, options, run, save


def test_option_identity_and_isolation():
    p = initialize(jax.random.key(1))
    x = j.ones((6, 70))
    original = net(p["base"], x)
    np.testing.assert_allclose(net(p["base"], x, p["bank"], j.arange(6)), original)
    (a, b), other = p["bank"]
    bank = ((a, b.at[2].set(1)), other)
    after = net(p["base"], x, bank, j.arange(6))
    assert np.where(np.linalg.norm(after - original, axis=1) > 1e-6)[0].tolist() == [3]
    assert sum(v.size for v in jax.tree.leaves(bank)) == 9080


@pytest.mark.parametrize("name", MODES)
def test_optimizer_ownership(name):
    p = initialize(jax.random.key(8), width=8)
    mode = MODES[name]
    tx = optimizer(p, mode, 0.001)
    delta, _ = tx.update(jax.tree.map(j.ones_like, p), tx.init(p), p)
    assert {
        k for k, v in delta.items() if any(np.any(x) for x in jax.tree.leaves(v))
    } == set(mode.train)


def test_padding_and_boundaries():
    x = j.array([[2.0], [4.0], [900.0], [8.0]])
    adv = gae(
        x,
        j.zeros_like(x),
        j.array([2.0]),
        j.array([[False], [True], [False], [False]]),
        j.array([[5], [2], [1], [5]]),
        j.array([[True], [True], [False], [True]]),
    )
    np.testing.assert_allclose(
        adv[:, 0], [2 + 4 * (GAMMA * LAM) ** 5, 4, 0, 8 + 2 * GAMMA**5], rtol=1e-6
    )


def test_annotation_and_label_blindness():
    table = lookup(
        [
            {"skill": "A", "start_m": 8, "length_m": 4},
            {"skill": "T", "start_m": 1, "length_m": 2},
        ],
        10,
    )
    assert table[[0, 25, 50, 80, 170]].tolist() == [1, 4, 4, 0, 1]
    p = initialize(jax.random.key(0))
    x = j.ones((20, 70))
    k = jax.random.key(2)
    z, _ = route(p, x, None, k, None, 10, MODES["emergent"].routing)
    np.testing.assert_array_equal(z, route(p, x, None, k, table, 10, "learned")[0])


def test_checkpoint_integrity(tmp_path):
    path = tmp_path / "checkpoint"
    p = initialize(jax.random.key(8))
    save(path, p, {"mode": "flat"})
    assert load(path)[1]["mode"] == "flat"
    with pytest.raises(FileExistsError):
        save(path, p, {})
    (path / "weights.msgpack").write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        load(path)


def test_holdout_guard(tmp_path):
    dest = tmp_path / "map"
    dest.mkdir()
    (dest / "meta.json").write_text(json.dumps({"split": "selection"}))
    with pytest.raises(ValueError, match="held-out"):
        run(
            options().parse_args(
                ["flat", "map", "--data", str(tmp_path), "--out", str(tmp_path / "out")]
            )
        )
