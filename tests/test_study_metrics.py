import json

import pytest

from jax_race.preview import NO_PROGRESS, TIME_LIMIT
from jax_race.section_scoring import COLLISION, SUCCESS, TIMEOUT
from jax_race.study_metrics import rank, status, summarize


def start(track, reason, seconds=5.0, cluster=0, section_id="s"):
    ok = reason == SUCCESS
    return {
        "map_id": track,
        "cluster": cluster,
        "section_id": section_id,
        "reason": reason,
        "success": ok,
        "seconds": seconds if ok else -1,
        "pace": 5 / seconds if ok else 0.0,
        "progress": 1.0 if ok else 0.2,
    }


def test_equal_maps_and_success_conditioned_metrics():
    rows = [start("a", SUCCESS)] * 3 + [start("a", COLLISION), start("b", TIMEOUT)]
    result = summarize(rows)
    assert result == pytest.approx(
        {
            "success": 0.375,
            "progress": 0.5,
            "collision_rate": 0.125,
            "timeout_rate": 0.5,
            "seconds": 5.0,
            "pace": 1.0,
            "worst_map": 0.0,
        }
    )
    json.dumps(result, allow_nan=False)
    missed = summarize([start("a", NO_PROGRESS), start("b", TIME_LIMIT)])
    assert missed["seconds"] is missed["pace"] is None
    assert missed["timeout_rate"] == 1
    with pytest.raises(ValueError):
        summarize([])


def test_equal_clusters_and_sections():
    rows = [start("a", SUCCESS)] * 4 + [
        start("a", COLLISION, section_id="other"),
        start("b", SUCCESS, 10, cluster=1),
    ]
    result = summarize(rows, section=True)
    assert result["success"] == 0.75
    assert result["seconds"] == 7.5
    assert result["pace"] == 0.75
    assert result["worst_map"] == 0.8


def metrics(success=0.97, pace=1.0, progress=0.99, worst_map=0.91):
    return {
        "success": success,
        "pace": pace,
        "progress": progress,
        "worst_map": worst_map,
    }


def test_rank_and_targets():
    good = metrics()
    assert rank(good) > rank(metrics(0.96, 1.2))
    assert rank(good) > rank(metrics(0.97, 0.95, 1.0))
    assert rank(good) > rank(metrics(0.97, 1.0, 0.98))
    assert status([good] * 5) == "improving"
    assert status([good] * 6) == "converged"
    poor_map = [metrics(worst_map=0.89)] * 6
    assert status(poor_map) == "plateaued"
    assert status(poor_map, section=True) == "converged"
    assert status([good] * 5 + [metrics(0.949)]) == "plateaued"


def test_window_changes_and_noise():
    baseline = [metrics()] * 3
    assert status(baseline + [metrics(0.98)] * 3) == "improving"
    assert status(baseline + [metrics(pace=1.01)] * 3) == "improving"
    assert status(baseline + [metrics(pace=0.99)] * 3) == "degraded"
    assert status([metrics(pace=1.06)] * 3 + baseline * 2) == "degraded"
    assert status([metrics(1.0)] * 3 + [metrics(0.96)] * 6) == "degraded"
    assert (
        status([metrics(), metrics(pace=0.95), metrics(pace=1.05)] * 2) == "improving"
    )
    assert (
        status([metrics(), metrics(0.95, 1.02), metrics(0.99, 0.98)] * 2) == "converged"
    )
    missing = [metrics(0, None, 0.3)] * 3
    assert status(missing * 2) == "plateaued"
    assert status(missing + [metrics(0, None, 0.4)] * 3) == "improving"


def test_paired_successes_guard_against_changing_finishers():
    from jax_race.study_metrics import paired_windows

    before = [
        dict(start("a", SUCCESS, 10), start=0),
        dict(start("a", SUCCESS, 15), start=1),
    ]
    after = [dict(start("a", SUCCESS, 9), start=0), dict(start("a", TIMEOUT), start=1)]
    result = paired_windows([before] * 3 + [after] * 3)
    assert result == pytest.approx({"paired_change": 0.1, "paired_starts": 1})
    assert status([metrics()] * 5 + [{**metrics(), **result}]) == "improving"
    with pytest.raises(ValueError, match="starts"):
        paired_windows([before] * 5 + [after[::-1]])
