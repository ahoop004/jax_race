import csv
import json

import pytest

from jax_race import zero_shot as zs


def test_full_sweep(tmp_path, monkeypatch):
    root = tmp_path / "source"
    out = tmp_path / "results"
    for label, seed in zs.TASKS:
        for budget in zs.BUDGETS:
            path = root / f"{label}_{seed}" / "checkpoints" / str(budget)
            path.mkdir(parents=True)
            envs, macros = zs.SHAPES[label]
            meta = {
                "mode": "flat",
                "routing": "base",
                "track": "jr_pilot_3C_38",
                "envs": envs,
                "macros": macros,
                "seed": seed,
                "updates": budget // 61440,
                "nominal_decisions": budget,
                "decisions": budget - 10,
                "sha256": "test",
            }
            (path / "run.json").write_text(json.dumps(meta))
    calls = []

    def evaluator(env, episodes, seed):
        assert (episodes, seed) == (64, 10042)
        calls.append(env)
        return lambda p: {
            "clean_completion_rate": 0.0,
            "collision_rate": 1.0,
            "timeout_rate": 0.0,
            "normalized_progress": 0.25,
            "lap_time_s": None,
        }

    from types import SimpleNamespace

    monkeypatch.setattr(
        zs, "simulator", lambda *a: SimpleNamespace(track=SimpleNamespace(length=1))
    )
    monkeypatch.setattr(zs, "validate_map", lambda *a: {"length_m": 1})
    monkeypatch.setattr(zs, "evaluator", evaluator)
    monkeypatch.setattr(zs, "load", lambda p: (None, {"sha256": "test"}))
    for task in range(6):
        zs.evaluate_track(root, tmp_path, out, task)
    assert len(calls) == 6
    zs.summarize(root, out)
    for name, n in [
        ("results", 270),
        ("summary", 15),
        ("by_checkpoint", 45),
        ("by_track", 90),
    ]:
        with (out / f"{name}.csv").open() as f:
            assert len(list(csv.DictReader(f))) == n
    with pytest.raises(FileExistsError):
        zs.evaluate_track(root, tmp_path, out, 0)
    report = out / (zs.TRACKS[0] + ".json")
    data = json.loads(report.read_text())
    data["rows"][0] = data["rows"][1]
    report.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="unexpected"):
        zs.summarize(root, out)
    meta["mode"] = "guided"
    (path / "run.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="wrong checkpoint"):
        list(zs.checkpoints(root))


def test_weighted_laps():
    rows = [
        {
            "track": "x",
            "seed": i,
            "episodes": 64,
            "clean_completion_rate": r,
            "normalized_progress": r,
            "collision_rate": 1 - r,
            "timeout_rate": 0,
            "lap_time_s": t,
        }
        for i, (r, t) in enumerate([(1.0, 30), (0.5, 60), (0.0, None)])
    ]
    result = zs.aggregate(rows, ["track"])[0]
    assert result["successful_laps"] == 96
    assert result["lap_time_s"] == 40
    assert result["clean_completion_rate"] == 0.5
