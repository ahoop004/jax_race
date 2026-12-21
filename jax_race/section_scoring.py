"""JAX section transitions using the V4 behavioral rewards and exit criteria.

Each leaf is a scalar or a batch. Distances are unwrapped metres relative to
the core entry. Skills 1..5 follow the policy action order A, B, S, T, R.
"""

from math import radians
from typing import NamedTuple

import jax
import jax.numpy as j

REASONS = (
    "running",
    "success",
    "invalid_handoff",
    "collision",
    "track_boundary",
    "reverse",
    "timeout",
)
RUNNING, SUCCESS, INVALID_HANDOFF, COLLISION, BOUNDARY, REVERSE, TIMEOUT = range(
    len(REASONS)
)

HEADING_LIMIT = radians(25.0)
SLIP_LIMIT = radians(15.0)


class Driver(NamedTuple):
    """Body velocity in m/s, heading error in radians and yaw rate in rad/s."""

    vx: jax.Array
    vy: jax.Array
    heading: jax.Array
    yaw: jax.Array


class Score(NamedTuple):
    x: jax.Array
    peak: jax.Array
    elapsed: jax.Array
    progress: jax.Array
    reward: jax.Array
    reason: jax.Array
    arrival: jax.Array
    quality: jax.Array


def signed_delta(current, previous, length):
    # Avoid adding half a lap to small increments in float32.
    d = current - previous
    return d - length * j.floor(d / length + 0.5)


def timeout(reference_s):
    return j.maximum(2.0, 3.0 * reference_s)


def handoff(skill, vx, vy, heading, goal_speed, limit=8.0):
    minimum = j.array([0.80, 0.60, 0.60, 0.50, 0.50])[skill - 1]
    ratio = vx / j.maximum(goal_speed, 1e-3)
    return (
        (j.abs(heading) <= HEADING_LIMIT)
        & (j.abs(j.arctan2(vy, vx)) <= SLIP_LIMIT)
        & (vx >= 1.0)
        & (vx <= limit + 1e-6)
        & (ratio >= minimum)
        & (ratio <= 1.15)
    )


def _tracking(error, scale):
    return 1.0 - j.minimum(j.abs(error) / scale, 1.0) ** 2


def _quality(skill, car, x, end, ref_speed, brake_speed, curvature, steer_rate):
    forward = car.vx * j.cos(car.heading) - car.vy * j.sin(car.heading)
    pace = j.clip(forward / j.maximum(ref_speed, 1e-6), 0.0, 1.0)
    heading = _tracking(car.heading, HEADING_LIMIT)
    slip = _tracking(j.arctan2(car.vy, car.vx), SLIP_LIMIT)
    error = (j.hypot(car.vx, car.vy) - brake_speed) / j.maximum(brake_speed, 1e-6)
    brake = _tracking(error, j.where(error > 0.0, 0.20, 0.40))
    entry = 0.70 * brake + 0.30 * slip
    exit_quality = 0.75 * pace + 0.25 * heading
    blend = j.clip(2 * x / end - 1.0, 0.0, 1.0)
    yaw = _tracking(car.yaw - forward * curvature, 2.0)
    return j.select(
        [skill == i for i in range(1, 6)],
        [
            0.80 * pace + 0.20 * heading,
            0.85 * brake + 0.15 * slip,
            0.75 * pace + 0.15 * slip + 0.10 * _tracking(steer_rate, 1.0),
            (1.0 - blend) * entry + blend * exit_quality,
            0.60 * pace + 0.25 * yaw + 0.15 * slip,
        ],
    )


def score(
    *,
    skill,
    old,
    peak,
    ds,
    initial,
    end,
    goal,
    elapsed,
    reference_s,
    ref_speed,
    goal_speed,
    brake_speed,
    curvature,
    previous,
    current,
    steer_rate,
    collision,
    boundary,
    dt=0.05,
    limit=8.0,
):
    """Advance one active tick. Arrival is -1 until the goal is crossed.

    Initial and peak start at the measured spawn offset. The core ends at
    end and handoff is scored at goal, after the extension. Steer rate is
    normalized by the actuator limit. Callers freeze finished rows.
    """
    speed = j.maximum(
        j.hypot(previous.vx, previous.vy), j.hypot(current.vx, current.vy)
    )
    # V4's projection jump check with the motion bound inferred from ST speeds.
    invalid = ~j.isfinite(ds + speed + current.heading + current.yaw + steer_rate)
    jump = invalid | (j.abs(ds) > 2 * dt * speed + 0.23)
    ds = j.where(jump, 0.0, ds)
    x = old + ds
    new_peak = j.maximum(peak, x)
    reverse = jump | (x < new_peak - 0.01)
    crossed = (old < goal) & (x >= goal)
    f = j.where(crossed, (goal - old) / j.where(crossed, ds, 1.0), 0.0)
    arrival = j.where(crossed, elapsed + f * dt, -1.0)
    heading = previous.heading + f * signed_delta(
        current.heading, previous.heading, 2 * j.pi
    )
    valid = handoff(
        skill,
        previous.vx + f * (current.vx - previous.vx),
        previous.vy + f * (current.vy - previous.vy),
        signed_delta(heading, 0.0, 2 * j.pi),
        goal_speed,
        limit,
    )
    deadline = timeout(reference_s)
    # Float32 accumulation can leave a nominally exact tick just shy of the deadline.
    eps = 1e-6 * deadline
    reason = j.select(
        [
            collision,
            boundary,
            reverse,
            crossed & (arrival <= deadline + eps),
            elapsed + dt + eps >= deadline,
        ],
        [
            COLLISION,
            BOUNDARY,
            REVERSE,
            j.where(valid, SUCCESS, INVALID_HANDOFF),
            TIMEOUT,
        ],
        default=RUNNING,
    )
    distance = goal - initial
    progress = j.clip((x - initial) / distance, 0.0, 1.0)
    quality = _quality(
        skill, current, x, end, ref_speed, brake_speed, curvature, steer_rate
    )
    quality = j.where(invalid, 0.0, quality)
    # Reward signed movement, but pay the quality bonus only on new ground.
    movement = (j.minimum(goal, x) - old) / distance
    gain = (j.minimum(goal, new_peak) - peak) / distance
    terminal = j.array([0.0, 2.0, -1.0, -2.0, -2.0, -2.0, -1.0])[reason]
    reward = terminal + movement + 0.5 * gain * quality - 0.5 * dt / reference_s
    return Score(x, new_peak, elapsed + dt, progress, reward, reason, arrival, quality)
