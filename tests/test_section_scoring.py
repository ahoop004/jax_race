import jax
import jax.numpy as j
import numpy as np
import pytest

from jax_race import section_scoring as s


def tick(**kwargs):
    car = s.Driver(4.0, 0.0, 0.0, 0.0)
    args = {
        "skill": 1,
        "old": 0.9,
        "peak": 0.9,
        "ds": 0.2,
        "initial": -1.0,
        "end": 0.8,
        "goal": 1.0,
        "elapsed": 0.5,
        "reference_s": 0.5,
        "ref_speed": 4.0,
        "goal_speed": 4.0,
        "brake_speed": 4.0,
        "curvature": 0.0,
        "current": car,
        "previous": car,
        "steer_rate": 0.0,
        "collision": False,
        "boundary": False,
    }
    return s.score(**(args | kwargs))


def test_interpolated_handoff_and_precedence():
    # An endpoint below the acceleration threshold can still be valid at crossing.
    valid = tick(current=s.Driver(3.0, 0.0, 0.0, 0.0), elapsed=1.97)
    assert valid.reason == s.SUCCESS and valid.progress == 1.0
    assert float(valid.arrival) == pytest.approx(1.995)
    assert tick(elapsed=1.98).reason == s.TIMEOUT
    assert tick(collision=True, boundary=True).reason == s.COLLISION
    assert tick(boundary=True).reason == s.BOUNDARY
    assert tick(goal_speed=6.0).reason == s.INVALID_HANDOFF
    assert tick(ds=0.0, elapsed=1.9499992).reason == s.TIMEOUT
    assert tick(ds=0.0, elapsed=2.1, reference_s=1.0).reason == s.RUNNING
    wrapped = tick(
        previous=s.Driver(4.0, 0.0, 3.10, 0.0),
        current=s.Driver(4.0, 0.0, -3.10, 0.0),
    )
    assert wrapped.reason == s.INVALID_HANDOFF


def test_jitted_skill_batch():
    def mixed(ids):
        return tick(skill=ids, curvature=0.5, steer_rate=1.0, brake_speed=3.0)

    out = jax.jit(mixed)(j.arange(1, 6))
    np.testing.assert_allclose(out.quality, [1.0, 0.15, 0.90, 1.0, 0.75])
    # Initial approach is included. Only 0.1 m of this 0.2 m step counts.
    np.testing.assert_allclose(out.reward, 2.0 + 0.025 * out.quality)
    assert tick(skill=4, old=0.0, peak=0.0, brake_speed=3.0).quality == pytest.approx(
        0.3
    )
    np.testing.assert_array_equal(
        s.handoff(j.arange(1, 6), 2.2, 0.0, 0.0, 4.0), [False, False, False, True, True]
    )
    assert not s.handoff(1, 4.0, 1.5, 0.0, 4.0)
    assert not s.handoff(2, 5.0, 0.0, 0.0, 4.0)


def test_signed_motion_and_quality_paid_once():
    ds = s.signed_delta(j.array([0.1, 9.9]), j.array([9.9, 0.1]), 10.0)
    np.testing.assert_allclose(ds, [0.2, -0.2], atol=1e-6)
    for movement in [-0.1, 2.0, j.nan]:
        out = tick(ds=movement)
        assert out.reason == s.REVERSE and j.isfinite(out.reward)
    out = tick(current=s.Driver(j.nan, 0.0, 0.0, 0.0))
    assert out.reason == s.REVERSE and j.isfinite(out.reward)
    back = tick(ds=-0.005)
    assert back.reason == s.RUNNING and back.reward < 0
    forward = tick(old=back.x, peak=back.peak, ds=0.005)
    assert float(back.reward + forward.reward) == pytest.approx(-0.1, abs=1e-6)
