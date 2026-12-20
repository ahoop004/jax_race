import csv
import json

import jax.numpy as jnp
import numpy as np
import pytest

from jax_race import phase1b as bench
from jax_race.multitrack import check_map, collect_groups, inventory, schedule


@pytest.mark.parametrize("active", bench.ACTIVE)
def test_exposure(active):
    plan = np.array(list(schedule(16, active, 128, 42)))
    assert plan.shape == (128, active)
    for cycle in plan.reshape(-1, 16):
        np.testing.assert_array_equal(sorted(cycle), np.arange(16))
    np.testing.assert_array_equal(
        np.bincount(plan[32:].flatten()) * (61440 // active), np.full(16, 368640)
    )
    np.testing.assert_array_equal(plan, list(schedule(16, active, 128, 42)))


def test_maps_and_invalid_cycle(tmp_path):
    assert len(inventory()) == 16
    with pytest.raises(ValueError):
        list(schedule(16, 4, 5, 42))
    path = tmp_path / "jr_fake"
    path.mkdir()
    (path / "meta.json").write_text(
        json.dumps({"split": "selection", "map_id": "fake"})
    )
    with pytest.raises(ValueError, match="training map"):
        check_map(tmp_path, "jr_fake")


def test_inactive_group_and_time_axes():
    class Group:
        def __init__(self, track):
            self.track = track
            self.steps = 0

        def rollout(self, p):
            assert p is policy
            self.steps += 1
            return (
                {
                    "valid": jnp.ones((10, 2), bool),
                    "adv": jnp.full((10, 2), self.track),
                },
                {"adv": jnp.full((2, 2), self.track)},
            )

    policy = object()
    groups = [Group(i) for i in range(3)]
    (lo, hi), counts = collect_groups(groups, [2, 0], policy)
    assert lo["adv"].shape == (10, 4) and hi["adv"].shape == (2, 4)
    np.testing.assert_array_equal(lo["adv"][0], [2, 2, 0, 0])
    np.testing.assert_array_equal(hi["adv"][-1], [2, 2, 0, 0])
    np.testing.assert_array_equal(counts, [20, 20])
    collect_groups(groups, [2, 1], policy)
    assert [g.steps for g in groups] == [1, 1, 2]


def test_reports(tmp_path):
    for i, active in enumerate(bench.ACTIVE, 1):
        folder = tmp_path / f"M{i}"
        folder.mkdir()
        (folder / "config.json").write_text(
            json.dumps({"smoke": False, "active": active})
        )
        (folder / "summary.json").write_text(
            json.dumps(
                {"case": folder.name, "active_tracks": active, "decisions": 16 * 360000}
            )
        )
        (folder / "tracks.json").write_text(
            json.dumps(
                {str(i): {"nominal": 368640, "valid": 360000} for i in range(16)}
            )
        )
    bench.summarize(tmp_path)
    with (tmp_path / "summary.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 5
    (folder / "tracks.json").write_text("{}")
    with pytest.raises(ValueError, match="incomplete"):
        bench.summarize(tmp_path)


def test_telemetry(tmp_path):
    f = tmp_path / "gpu.csv"
    f.write_text("time, 45, 650, 57.4\ntime, 55, 660, 58.7\n")
    assert bench.telemetry(f) == {
        "gpu_samples": 2,
        "gpu_util_pct": 50.0,
        "peak_mib": 660.0,
    }
