import numpy as np
import pytest
from PIL import Image

from jax_race import behavior_data as b


def rows():
    return [
        {
            "split": split,
            "panel": "balanced",
            "map_id": f"map{i}",
            "name": f"jr_map{i}",
            "map_path": f"map{i}.yaml",
            "length_m": 16.0,
            "sections": [
                {
                    "section_id": skill + level,
                    "skill": skill,
                    "severity_bin": level,
                    "direction": None,
                }
                for level in b.LEVELS
                for skill in b.SKILLS
            ],
        }
        for i, split in enumerate(b.SPLITS)
    ]


def test_section_sampling():
    sample = b.sample_sections(rows(), "selection", "B", 50)
    assert sample == b.sample_sections(rows(), "selection", "B", 50)
    assert {name for name, _ in sample} == {"jr_map1"}
    assert {s["skill"] for _, s in sample} == {"B"}
    assert {s["severity_bin"] for _, s in sample} == set(b.LEVELS)
    assert (
        b.sample_sections(rows(), "train", "T", 1, severity="high")[0][1]["section_id"]
        == "Thigh"
    )
    with pytest.raises(ValueError, match="eligible"):
        b.sample_sections(rows()[:1], "final_test", "R", 1)


def test_cache_replay(monkeypatch, tmp_path):
    src = tmp_path / "maps"
    src.mkdir()
    (src / "map0.yaml").write_text(
        "image: map0.png\norigin: [0, 0, 0]\nresolution: 1\n"
    )
    Image.new("L", (10, 10), 255).save(src / "map0.png")
    (src / "map0_centerline.csv").write_text("x,y\n3,3\n7,3\n7,7\n3,7\n")
    (src / "map0_difficulty.csv").write_text("s,x,y,k,w,v\n0,3,3,0,2,7\n8,7,7,0,2,6\n")
    data = tmp_path / "data"
    monkeypatch.setattr(b, "inventory", lambda _: rows())
    assert b.prepare(tmp_path, data, "balanced", "train") == rows()[:1]
    meta, sections, profile = b.load_map(data, "jr_map0")
    np.testing.assert_array_equal(profile, [[0, 0, 2, 7], [8, 0, 2, 6]])
    assert meta["length_m"] == 16 and sections == rows()[0]["sections"]
    monkeypatch.setattr(b, "convert", lambda *_: pytest.fail("unexpected reconversion"))
    b.prepare(tmp_path, data, "balanced", "train")
    (data / "jr_map0" / "sections.json").write_text("[]")
    with pytest.raises(ValueError, match="changed cached asset"):
        b.prepare(tmp_path, data, "balanced", "train")


def test_winding_small_track():
    from types import SimpleNamespace

    from jax_race.env import _winding_point

    # A 4 m square track cannot meet the legacy 3 m clearance.
    raster = np.zeros((7, 7))
    raster[1:6, 1:6] = 255
    raster[2:5, 2:5] = 0
    track = SimpleNamespace(
        xs=[1.5, 5.5, 5.5, 1.5, 1.5],
        ys=[1.5, 1.5, 5.5, 5.5, 1.5],
        occ_map=raster,
        resolution=1.0,
        ox=0.0,
        oy=0.0,
        oyaw=0.0,
    )
    point, direction = _winding_point(track)
    np.testing.assert_array_equal(point, [3.5, 3.5])
    assert direction == 1
    track.occ_map[:] = 255
    with pytest.raises(ValueError, match="No safe winding"):
        _winding_point(track)
