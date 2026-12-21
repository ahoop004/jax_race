import csv
import json

import jax
import numpy as np
import pytest

from jax_race.maps import SKILLS
from jax_race.policy import initialize
from jax_race.preview import OBS_DIM
from jax_race.run import load, save
from jax_race.specialist_ppo import action
from jax_race.specialists import (
    UPDATES,
    assemble,
    check_frozen,
    plateau,
    rank,
    read_stage,
)


def test_specialist_protocol():
    assert 61440 * UPDATES[0] == 1843200
    assert 61440 * sum(UPDATES[1:]) == 2703360
    ok = {"success": 0.96, "progress": 0.99, "seconds": 4.0}
    fast = dict(ok, seconds=3.9, progress=0.98)
    unsafe = dict(fast, success=0.94)
    assert rank(fast) > rank(ok) > rank(unsafe)
    assert plateau([ok, ok, ok])
    assert not plateau([ok, ok, fast])
    assert not plateau([unsafe, ok, ok])


def test_independent_bank(tmp_path):
    cfg = {
        "protocol": "fixture",
        "seed": 42,
        "envs": 8,
        "steps": 16,
        "updates": [2] * 6,
    }
    base = initialize(jax.random.key(42), obs_dim=OBS_DIM)
    metrics = {"success": 0.0, "progress": 0.1, "seconds": None}
    meta = {
        "mode": "flat",
        "route": 0,
        "seed": 42,
        "protocol": "fixture",
        "obs_dim": OBS_DIM,
        "selected_steps": 256,
        "decisions": 256,
        "allocated": 256,
        "validation": metrics,
    }
    save(tmp_path / "backbone/best", base, meta)
    _, parent = read_stage(tmp_path, cfg, 0)
    x = jax.random.normal(jax.random.key(7), (8, OBS_DIM))
    expected = [action(base, x, 0)]
    for i, skill in enumerate(SKILLS, 1):
        bank = tuple((a, b.at[i - 1].set(i * 0.001)) for a, b in base["bank"])
        child = dict(base, bank=bank)
        expected.append(action(child, x, i))
        save(
            tmp_path / f"L{i}/best",
            child,
            dict(
                meta,
                mode="specialist",
                skill=skill,
                route=i,
                baseline=metrics,
                parent=parent["sha256"],
                selected_steps=128,
            ),
        )

    with pytest.raises(ValueError, match="Incompatible"):
        read_stage(tmp_path, dict(cfg, seed=43), 2)
    with pytest.raises(ValueError, match="nonzero"):
        check_frozen(base, base, 1)
    with pytest.raises(AssertionError):
        check_frozen(base, child, 1)

    path = tmp_path / "L3/best/run.json"
    original = path.read_text()
    path.write_text(json.dumps(dict(json.loads(original), parent="different")))
    with pytest.raises(ValueError, match="Wrong specialist"):
        assemble(tmp_path, cfg)
    path.write_text(original)
    assemble(tmp_path, cfg)
    p, info = load(tmp_path / "bank")
    assert info["cumulative_decisions"] == 1536
    with (tmp_path / "summary.csv").open() as f:
        assert [r["skill"] for r in csv.DictReader(f)] == list(SKILLS)
    for route, output in enumerate(expected):
        np.testing.assert_array_equal(action(p, x, route), output)
