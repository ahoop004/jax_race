"""One compiled single-track task, with dynamic section IDs and rolling starts."""

from typing import NamedTuple

import jax
import jax.numpy as j
import numpy as np

from . import section_scoring as scoring
from .env import observe, simulator
from .maps import SKILLS

REASONS = (*scoring.REASONS, "reset_failed")
RESET_FAILED = len(scoring.REASONS)
DECEL = 5.0


class SectionState(NamedTuple):
    sim: object
    index: jax.Array
    initial: jax.Array
    reference_s: jax.Array
    score: scoring.Score
    entry_s: jax.Array
    exit_s: jax.Array


def extension(target, sections, lap):
    """V4 exit clearance. Never extend acceleration into the next braking zone."""
    distance = {"A": 1.0, "B": 1.5, "S": 2.0, "T": 2.0, "R": 2.0}[target["skill"]]
    for other in sections:
        if other["section_id"] == target["section_id"]:
            continue
        gap = (other["start_m"] - target["start_m"]) % lap - target["length_m"]
        if gap < -1e-7:
            return 0.0
        overlap = (
            0.0
            if target["skill"] == "A" and other["skill"] == "B"
            else other["length_m"] / 2
        )
        distance = min(distance, max(gap, 0.0) + overlap)
    return distance


class Profile:
    """Periodic V4 reference profile, capped at the simulator speed limit."""

    def __init__(self, rows, lap, limit):
        s, curvature, width, speed = np.asarray(rows, dtype=float).T
        if not (
            s[0] == 0
            and s[-1] < lap
            and np.all(np.diff(s) > 0)
            and np.isfinite(rows).all()
            and np.all(width > 0)
            and np.all(speed > 0)
        ):
            raise ValueError("Invalid section profile")
        speed = np.minimum(speed, limit)
        cost = speed**2 + 2 * DECEL * s
        suffix = np.minimum.accumulate(cost[::-1])[::-1]
        brake = np.sqrt(np.minimum(suffix, suffix[0] + 2 * DECEL * lap) - 2 * DECEL * s)
        inverse = 1 / np.r_[speed, speed[0]]
        dt = np.diff(np.r_[s, lap]) * (inverse[1:] + inverse[:-1]) / 2
        values = np.column_stack((curvature, width, speed, brake))
        self.values = j.asarray(
            np.column_stack((np.vstack((values, values[0])), np.r_[0, dt.cumsum()])),
            j.float32,
        )
        self.s = j.asarray(np.r_[s, lap], j.float32)
        self.lap = lap

    def preview(self, distance):
        """Raw signed curvature then full width, 0.5 to 10 m ahead."""
        samples = jax.vmap(self.at)(distance + 0.5 * j.arange(1, 21))
        return j.concatenate(samples[:2])

    def at(self, distance):
        """Interpolate kappa, width, speed, braking envelope and unwrapped reference clock."""
        s = distance % self.lap
        i = j.searchsorted(self.s, s, side="right").clip(1, len(self.s) - 1)
        f = (s - self.s[i - 1]) / (self.s[i] - self.s[i - 1])
        values = self.values[i - 1] + f * (self.values[i] - self.values[i - 1])
        clock = values[4] + j.floor(distance / self.lap) * self.values[-1, 4]
        return values[0], values[1], values[2], values[3], clock


def driver(sim):
    _, _, _, v, _, yaw, beta = sim.cartesian_states[0]
    return scoring.Driver(
        v * j.cos(beta), v * j.sin(beta), sim.frenet_states[0, 2], yaw
    )


class RollingTask:
    """Common physics, observations and feasible rolling starts for laps and sections."""

    def __init__(self, data, name, meta, rows, preview, limit):
        self.preview = preview
        self.name = name
        self.env = simulator(data, name, limit)
        self.p = self.env.params
        self.dt = self.p.timestep * self.p.timestep_ratio
        self.lap = self.env.track.length
        if not np.isclose(self.lap, meta["length_m"], rtol=0.002):
            raise ValueError("Profile and simulator lengths disagree")
        self.profile = Profile(rows, meta["length_m"], self.p.v_max)
        self.scale = meta["length_m"] / self.lap

    def observe(self, sim):
        obs = observe(self.env.get_obs(sim))
        if self.preview:
            s = sim.frenet_states[0, 0] * self.scale
            obs = j.concatenate((obs, self.profile.preview(s)))
        return obs

    def _pose(self, start, k, width, brake, v, lateral, heading):
        from f1tenth_gym_jax.envs.utils import State

        steer = j.arctan((self.p.lf + self.p.lr) * k)
        track = self.env.track
        x, y, psi = track.frenet_to_cartesian_jax(start / self.scale, lateral, heading)
        frenet = j.stack(track.cartesian_to_frenet_jax(x, y, psi))[None, :]
        cart = j.array([[x, y, steer, v, psi, v * k, 0.0]])
        zeros = j.zeros(1)
        sim = State(
            cartesian_states=cart,
            last_cartesian_states=cart,
            frenet_states=frenet,
            last_frenet_states=frenet,
            step=j.int32(0),
            num_laps=j.zeros(1, j.int32),
            done=j.zeros(1, bool),
            rewards=zeros,
            collisions=j.zeros(1, bool),
            scans=j.zeros((1, self.p.num_beams)),
            prev_winding_vector=cart[:, :2] - self.env.winding_point,
            accumulated_angles=zeros,
            last_accumulated_angles=zeros,
        )
        sim = self.env._collisions(sim)
        error = scoring.signed_delta(frenet[0, 0] * self.scale, start, self.profile.lap)
        valid = (
            (width > self.p.width)
            & (steer >= self.p.s_min)
            & (steer <= self.p.s_max)
            & (v <= brake + 1e-5)
            & (v**2 * j.abs(k) <= self.p.mu * 9.81)
            & (j.abs(error) <= 0.05)
            & (j.abs(frenet[0, 2]) < j.pi / 2)
            & ~sim.collisions[0]
        )
        return sim, error, valid

    def _rolling_start(self, key, idx=None):
        pose_key, scan_key = jax.random.split(key)

        def draw(attempt):
            return (
                attempt + 1,
                *self._spawn(jax.random.fold_in(pose_key, attempt), idx),
            )

        _, sim, initial, ok = jax.lax.while_loop(
            lambda c: (~c[3]) & (c[0] < 32), lambda c: draw(c[0]), draw(j.int32(0))
        )
        sim = self.env._scan(sim, scan_key)
        return sim, initial, ok

    def _advance(self, key, prev, action):
        action = j.clip(action, -1.0, 1.0)
        controls = action * j.array([self.p.sv_max, self.p.a_max])
        _, sim, _, _, _ = self.env.step_env(key, prev, {"agent_0": controls})
        # Upstream RK4 constrains derivatives, which allows substep overshoot.
        cart = sim.cartesian_states
        cart = cart.at[0, 3].set(j.clip(cart[0, 3], self.p.v_min, self.p.v_max))
        sim = sim.replace(cartesian_states=cart)
        return sim


class SectionEnv(RollingTask):
    """Scalar pure reset/step methods for jit, vmap and scan. No auto-reset.

    Use index(section_id) on the host before dispatch. A failed reset is a
    terminal RESET_FAILED row, never a valid transition for learning.
    """

    def __init__(self, data, name, split, preview=False):
        from .behavior_data import load_map

        meta, sections, rows = load_map(data, name)
        if meta["split"] != split or not sections:
            raise ValueError(f"{name} has no behavioral sections for {split}")
        super().__init__(data, name, meta, rows, preview, 4000)
        self.sections = sections
        self.ids = tuple(t["section_id"] for t in sections)
        self.skill = j.array([SKILLS.index(t["skill"]) + 1 for t in sections], j.int32)
        self.start = j.array([t["start_m"] for t in sections], j.float32)
        self.end = j.array([t["length_m"] for t in sections], j.float32)
        self.goal = self.end + j.array(
            [extension(t, sections, meta["length_m"]) for t in sections], j.float32
        )

    def index(self, section_id):
        return self.ids.index(section_id)

    def _spawn(self, key, idx):
        u = jax.random.uniform(key, (4,))
        approach = (1 + u[0]) * j.where(self.skill[idx] == 1, 1.0, 2.0)
        start = self.start[idx] - approach
        k, width, ref, brake, _ = self.profile.at(start)
        v = 0.75 * ref + u[1] * (j.minimum(1.10 * ref, self.p.v_max) - 0.75 * ref)
        lateral = 0.2 * (width - self.p.width) * (2 * u[2] - 1)
        heading = j.deg2rad(7.5) * (2 * u[3] - 1)
        sim, error, valid = self._pose(start, k, width, brake, v, lateral, heading)
        valid &= approach - error + self.goal[idx] <= self.profile.lap
        return sim, error - approach, valid

    def reset(self, key, index):
        idx = j.asarray(index, j.int32)
        good_id = (idx >= 0) & (idx < len(self.ids))
        idx = j.clip(idx, 0, len(self.ids) - 1)
        sim, initial, ok = self._rolling_start(key, idx)
        reference = (
            self.profile.at(self.start[idx] + self.goal[idx])[4]
            - self.profile.at(self.start[idx] + initial)[4]
        )
        reason = j.where(ok & good_id, scoring.RUNNING, RESET_FAILED).astype(j.int32)
        score = scoring.Score(
            initial,
            initial,
            j.float32(0),
            j.float32(0),
            j.float32(0),
            reason,
            j.float32(-1),
            j.float32(0),
        )
        return self.observe(sim), SectionState(
            sim, idx, initial, reference, score, j.float32(-1), j.float32(-1)
        )

    def step(self, key, state, action):
        """Normalized steering rate and acceleration. Freeze finished slots with zero reward."""
        prev, i, initial, reference, old, entry_s, exit_s = state
        sim = self._advance(key, prev, action)
        cart = sim.cartesian_states
        s, lateral, _ = sim.frenet_states[0]
        k, width, speed, brake, _ = self.profile.at(s * self.scale)
        ds = scoring.signed_delta(s, prev.frenet_states[0, 0], self.lap) * self.scale
        result = scoring.score(
            skill=self.skill[i],
            old=old.x,
            peak=old.peak,
            ds=ds,
            initial=initial,
            end=self.end[i],
            goal=self.goal[i],
            elapsed=old.elapsed,
            reference_s=reference,
            ref_speed=speed,
            goal_speed=self.profile.at(self.start[i] + self.goal[i])[2],
            brake_speed=brake,
            curvature=k,
            previous=driver(prev),
            current=driver(sim),
            steer_rate=(cart[0, 2] - prev.cartesian_states[0, 2])
            / (self.dt * self.p.sv_max),
            collision=sim.collisions[0],
            boundary=j.abs(lateral) > width / 2,
            dt=self.dt,
            limit=self.p.v_max,
        )
        active = old.reason == scoring.RUNNING

        def crossing(bound, recorded):
            crossed = (recorded < 0) & (old.x < bound) & (result.x >= bound)
            fraction = (bound - old.x) / j.where(crossed, result.x - old.x, 1.0)
            return j.where(crossed, old.elapsed + fraction * self.dt, recorded)

        next_state = state._replace(
            sim=sim,
            score=result,
            entry_s=crossing(0.0, entry_s),
            exit_s=crossing(self.end[i], exit_s),
        )
        next_state = jax.tree.map(lambda a, b: j.where(active, a, b), next_state, state)
        return (
            self.observe(next_state.sim),
            next_state,
            j.where(active, result.reward, 0.0),
            next_state.score.reason != scoring.RUNNING,
        )
