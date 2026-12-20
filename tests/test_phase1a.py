import json
from contextlib import ExitStack

import numpy as np

from jax_race.convergence import displacement, summarize
from jax_race.phase1a import EVALS, SHAPES, TASKS, K, Monitor
from jax_race.run import load, options, run


def test_grid():
    assert len(set(TASKS)) == 15
    assert len(EVALS) == 22 and {0, 30, 100, 200} <= set(EVALS)
    assert {a * b * K for a, b in SHAPES.values()} == {61440}
    assert displacement(99, 2, 100) == 3
    assert displacement(2, 99, 100) == -3


def test_convergence():
    rows = [
        {
            "nominal_decisions": i * 10,
            "training_s": i,
            "clean_completion_rate": v,
            "normalized_progress": v,
            "lap_time_s": 50 if v else None,
        }
        for i, v in enumerate([0, 1, 0.5, 1, 1, 1])
    ]
    assert summarize(rows[:3])["stable_d95"] is None
    result = summarize(rows)
    assert result["stable_d95"] == 30 and result["d90"] == 10
    assert np.isclose(result["progress_auc"], 0.8)


def test_monitor_does_not_change_training(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import jax
    import jax.numpy as j

    class Env:
        track = SimpleNamespace(length=100.0)
        params = SimpleNamespace(
            max_steps=2, sv_max=1.0, a_max=1.0, timestep=0.01, timestep_ratio=5
        )

        def reset(self, key):
            return {"agent_0": jax.random.uniform(key, (71,))}, self.state(0)

        def state(self, t):
            return State(
                j.array([[t * 10.0]]),
                j.zeros((1, 4)),
                j.array([False]),
                j.array([0]),
                j.array(t),
            )

        def step_env(self, key, state, action):
            t = state.t + 1
            return (
                {"agent_0": jax.random.uniform(key, (71,))},
                self.state(t),
                {"agent_0": action["agent_0"][0]},
                {"agent_0": t == 2},
                {},
            )

    from typing import NamedTuple

    class State(NamedTuple):
        frenet_states: object
        cartesian_states: object
        collisions: object
        num_laps: object
        t: object

    monkeypatch.setattr("jax_race.run.simulator", lambda *_: Env())
    (tmp_path / "meta.json").write_text(json.dumps({"split": "train", "length_m": 100}))
    a = options().parse_args(
        [
            "flat",
            ".",
            "--data",
            str(tmp_path),
            "--out",
            str(tmp_path / "plain"),
            "--updates",
            "2",
            "--envs",
            "2",
            "--macros",
            "1",
            "--limit",
            "2",
        ]
    )
    run(a)
    original = load(a.out)[1]
    a.out = tmp_path / "observed"
    with ExitStack() as stack:
        monitor = Monitor(a, tmp_path, stack, None)
        run(a, observer=monitor)
        for n in (30, 100):
            monitor.record(n, load(a.out)[0], n * 4)
            assert load(tmp_path / "checkpoints" / str(n * 10))[1]["decisions"] == n * 4
    assert original["sha256"] == load(a.out)[1]["sha256"]
    assert monitor.rows[0]["timeout_rate"] == 1
    assert np.isclose(monitor.rows[0]["normalized_progress"], 0.2)
    assert monitor.rows[0]["lap_time_s"] is None
