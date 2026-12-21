import json

import numpy as np
import pytest

from jax_race import section_plan as plan


def test_complete_linkage_with_context_and_length():
    def features(k):
        approach = np.zeros((3, 20))
        approach[0] = k
        return approach, np.zeros((3, 51)), np.zeros((3, 50))

    # Opposite signs differ only on the approach. A single-link chain
    # could merge them via a straight, but complete linkage must not.
    signed = [features(k) for k in (-0.015, 0, 0.015)]
    labels = plan._clusters([5] * 3, signed)
    assert labels[0] != labels[2] and len(set(labels)) == 2
    assert len(set(plan._clusters([5, 5.5], [features(0)] * 2))) == 1
    assert len(set(plan._clusters([5, 5.51], [features(0)] * 2))) == 2
    preview = features(0)
    preview[-1][2] = 0.31
    assert len(set(plan._clusters([5, 5], [features(0), preview]))) == 2


def test_balance():
    rows = [
        {"severity_bin": level, "direction": side, "cluster": c, "eligible": True}
        for level, side, c in [
            ("low", "left", 1),
            ("low", "left", 1),
            ("low", "left", 2),
            ("low", "right", 3),
            ("high", "left", 4),
        ]
    ]
    plan._balance(rows)
    assert [r["geometry_weight"] for r in rows] == [1 / 16, 1 / 16, 1 / 8, 1 / 4, 1 / 2]


def test_catalog_and_training_only_probes(monkeypatch, tmp_path):
    profile = np.array([[0, 0, 2, 9], [2, 0, 2, 8.2], [4, 0, 2, 7], [6, 0, 2, 7.5]])
    sections = [
        {
            "section_id": uid,
            "skill": uid[0],
            "direction": None,
            "severity_bin": "low",
            "start_m": start,
            "length_m": 2,
        }
        for uid, start in [("A-wrap", 6), ("A-flat", 0), ("A-good", 4), ("B", 2)]
    ]
    meta = {"map_id": "tiny", "split": "train", "length_m": 8}
    monkeypatch.setattr(plan, "load_map", lambda *_: (meta, sections, profile))
    rows = plan.catalog(tmp_path, ["tiny"], "train")
    assert {r["section_id"]: r["speed_delta"] for r in rows} == {
        "A-wrap": 0.5,
        "A-flat": 0.0,
        "A-good": 0.5,
        "B": 1.0,
    }
    good = {"success": 1, "progress": 1}
    results = {"A-wrap": {"success": 0, "progress": 0}, "A-good": good, "B": good}
    out = plan.apply_probes(rows, results)
    assert json.loads(json.dumps(out, allow_nan=False)) == out
    assert all("weight" not in row for row in rows)
    by_id = {row["section_id"]: row for row in out}
    assert by_id["A-flat"]["weight"] == by_id["A-flat"]["geometry_weight"] == 0
    assert by_id["A-wrap"]["weight"] > by_id["A-good"]["weight"] >= 0.25
    assert by_id["A-wrap"]["weight"] + by_id["A-good"]["weight"] == pytest.approx(1)
    assert by_id["B"]["weight"] == 1
    with pytest.raises(ValueError, match="Probe IDs"):
        plan.apply_probes(rows, {**results, "A-flat": good})
    with pytest.raises(ValueError, match="Invalid probe"):
        plan.apply_probes(rows, {**results, "B": {"success": np.nan, "progress": 0}})
    with pytest.raises(ValueError, match="split"):
        plan.catalog(tmp_path, ["tiny"], "selection")
    meta["split"] = "selection"
    validation = plan.catalog(tmp_path, ["tiny"], "selection")
    assert {r["cluster"] for r in rows}.isdisjoint(r["cluster"] for r in validation)
    with pytest.raises(ValueError, match="training"):
        plan.apply_probes(validation, results)
    sections.append(sections[0])
    with pytest.raises(ValueError, match="duplicate"):
        plan.catalog(tmp_path, ["tiny"], "selection")
