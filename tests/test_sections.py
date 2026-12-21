import jax
import jax.numpy as j
import numpy as np
import pytest

from jax_race.sections import Profile, SectionEnv, extension


def test_profile_across_seam():
    rows = [[0, 0.1, 3, 2], [1, 0, 4, 9.28], [2, -0.1, 3, 4], [3, 0, 3, 8]]
    profile = Profile(rows, 4.0, 8.0)
    k, _, v, brake, clock = jax.jit(jax.vmap(profile.at))(
        j.array([-1.0, 0.0, 1.0, 3.0, 4.0, 5.0])
    )
    np.testing.assert_allclose(k, [0, 0.1, 0, 0, 0.1, 0])
    np.testing.assert_allclose(v, [8, 2, 8, 8, 2, 8])
    assert float(brake[0]) == pytest.approx(np.sqrt(2**2 + 2 * 5 * 1))
    np.testing.assert_allclose(clock[3:] - clock[:3], 1.0)
    assert float(clock[1] - clock[0]) == pytest.approx((1 / 8 + 1 / 2) / 2)


def test_exit_preserves_core_across_seam():
    a = {"section_id": "a", "skill": "A", "start_m": 98, "length_m": 2}
    b = {"section_id": "b", "skill": "B", "start_m": 0.25, "length_m": 1}
    assert extension(a, [a, b], 100) == 0.25
    assert extension(a, [a, {**b, "skill": "T"}], 100) == 0.75
    assert extension(a, [a, {**b, "start_m": 99}], 100) == 0


def test_section_split_guard(monkeypatch):
    monkeypatch.setattr(
        "jax_race.behavior_data.load_map", lambda *_: ({"split": "selection"}, [{}], [])
    )
    with pytest.raises(ValueError, match="train"):
        SectionEnv(".", "held-out", "train")
