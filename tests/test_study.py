from collections import Counter
from typing import NamedTuple

import jax
import jax.numpy as j
import numpy as np
import pytest

from jax_race.policy import initialize
from jax_race.specialist_ppo import build_collector
from jax_race.study import config, read_rows, write_json
from jax_race.study_train import schedule


def test_study_panel_and_grid():
    cfg = config(False)
    assert len(set(cfg["train"])) == 20
    assert len(set(cfg["selection"])) == 9
    assert not set(cfg["train"]).intersection(cfg["selection"])
    assert "hairpin_to_hairpin_02" not in cfg["train"]
    laps = cfg["envs"] * cfg["lap_steps"]
    assert laps == cfg["section_interval"] == 61440
    assert cfg["envs"] * cfg["section_steps"] == 15360
    assert cfg["fork"] == 50 * laps
    assert cfg["fork"] % cfg["interval"] == 0
    assert (
        5 * cfg["limits"]["specialist"][1] + cfg["fork"] + cfg["limits"]["selector"][0]
        == cfg["limits"]["flat"][1]
    )
    for i in (0, 5):
        names = [
            name
            for u in range(i, i + 5)
            for name in schedule(cfg["train"], None, {}, u, 4, 42)
        ]
        assert sorted(names) == sorted(cfg["train"])


def test_schedule_uses_start_frequencies():
    masses = {"short": 0.2, "long": 0.8}
    counts = Counter()
    for u in range(100):
        for name in schedule(list(masses), masses, counts, u, 2, 42):
            counts[name] += 10 if name == "short" else 2
    assert counts["short"] / sum(counts.values()) == pytest.approx(0.2, abs=0.025)


def test_changed_sections_rejected(tmp_path):
    write_json(tmp_path / "selection.json", [])
    with pytest.raises(ValueError, match="inventory"):
        read_rows(tmp_path, {"selection_digest": "bad"}, "selection")


class Score(NamedTuple):
    reason: jax.Array


class State(NamedTuple):
    index: jax.Array
    score: Score


class ResetEveryTick:
    sections = ({"skill": "A"}, {"skill": "B"}, {"skill": "A"})

    def reset(self, key, index):
        return j.ones(110), State(index, Score(j.int32(0)))

    def step(self, key, state, action):
        return j.ones(110), state, j.float32(0), j.bool_(True)


def test_realized_sampling_matches_probabilities():
    key = jax.random.key(42)
    env = ResetEveryTick()
    with pytest.raises(ValueError, match="probabilities"):
        build_collector(env, 1, 8, 10, [0, 2], probabilities=[0.5, 0])
    start, collect = build_collector(env, 1, 32, 32, [0, 2], probabilities=[1, 4])
    params = initialize(key, width=8, obs_dim=110)
    _, _, checks = collect(params, start(key), 1024)
    freq = np.array(checks["starts"])
    assert freq.sum() == 1024 and freq[1] == 0
    assert freq[2] / freq.sum() == pytest.approx(0.8, abs=0.04)
