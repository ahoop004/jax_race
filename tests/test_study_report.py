import csv
import json

import pytest

from jax_race import study_report as sr


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def start(i, success=1, seconds=5):
    return {
        "start": i,
        "map_id": "map",
        "success": success,
        "progress": float(success),
        "pace": 5 / seconds if success else 0.0,
        "seconds": seconds if success else -1.0,
        "reason": 1 if success else 3,
        "usage": [5, 0, 0, 0, 0, 0],
        "decisions": 5,
    }


def test_control_panels(tmp_path, monkeypatch):
    calls = []

    def checkpoint(root, cfg, folder):
        calls.append(folder)
        return None, {}

    def panels(root, cfg, split, skill):
        assert split == "selection"
        yield skill

    def evaluate(panel, params, route):
        i = route if isinstance(route, int) else 0
        row = {**start(0), "usage": [5 * int(j == i) for j in range(6)]}
        if panel == [None]:
            return [row]
        return [dict(row, section_id=s, skill=s, cluster=s) for s in sr.SKILLS]

    monkeypatch.setattr(sr, "checkpoint", checkpoint)
    monkeypatch.setattr(sr, "panels", panels)
    monkeypatch.setattr(sr, "evaluate", evaluate)
    sr.controls(tmp_path, {})
    assert calls == ["bank"]
    assert len(read(tmp_path / "transfer.csv")) == 30
    assert len(read(tmp_path / "transfer_by_cluster.csv")) == 30
    assert len(read(tmp_path / "controls_by_map.csv")) == 8
    rows = read(tmp_path / "controls.csv")
    assert [r["policy"] for r in rows] == list(sr.ROUTES)
    assert float(rows[4]["share_L4"]) == 1.0


def test_equal_budget_report(tmp_path):
    def save(name, obj):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps(obj))

    cfg = {"fork": 10, "selection": ["map"], "laps_per_map": 3}
    skills = [{"route": i, "decisions": 2, "selected_steps": 1} for i in range(1, 6)]
    save(
        "bank/run.json",
        {"cumulative_decisions": 20, "probe_decisions": 7, "skills": skills},
    )
    save("sampling.json", {"probe_decisions": 7})
    for stage in ("flat", *sr.DRIVERS[1:], "selector"):
        steps = {"flat": [10, 30], "selector": [5, 10]}.get(stage, [1, 2])
        offset = {"flat": 0, "selector": 20}.get(stage, 10)
        history = [
            {
                "decisions": n,
                "cumulative_decisions": n + offset,
                "status": "improving",
                "success": 0.5,
                "usage": [5, 0, 0, 0, 0, 0],
            }
            for n in steps
        ]
        save(f"{stage}/history.json", history)
        save(
            f"{stage}/result.json",
            dict(
                history[-1],
                selected_steps=steps[0],
                first_convergence=None,
                evaluation_decisions=10,
                validation={"success": 0.5},
            ),
        )
    save("flat/trials/30.json", [start(1, 0), start(0), start(2)])
    save("selector/trials/30.json", [start(0, seconds=4), start(1), start(2, 0)])
    sr.report(tmp_path, cfg)
    assert len(read(tmp_path / "summary.csv")) == 7
    assert len(read(tmp_path / "curves.csv")) == 14
    (match,) = read(tmp_path / "matched.csv")
    assert int(match["training_decisions"]) == 30
    assert int(match["selector_including_probes"]) == 37
    assert int(match["paired_successes"]) == 1
    assert float(match["selector_faster_pct"]) == pytest.approx(20.0)
    save("selector/trials/30.json", [start(0, 0), start(1, 0), start(2, 0)])
    assert sr._pairs(tmp_path, cfg, 30, 7)["selector_faster_pct"] is None
    save("selector/trials/30.json", [start(0), start(1), start(1)])
    with pytest.raises(ValueError, match="duplicate"):
        sr.report(tmp_path, cfg)
    save("bank/run.json", {"cumulative_decisions": 15, "probe_decisions": 7})
    with pytest.raises(ValueError, match="bank"):
        sr.report(tmp_path, cfg)
