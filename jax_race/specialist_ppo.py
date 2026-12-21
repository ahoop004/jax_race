"""Flat and fixed-skill PPO. One decision per tick, no manager or macro padding."""

import jax
import jax.numpy as j
import numpy as np
import optax

from .maps import SKILLS
from .policy import N, ll_value, net
from .ppo import STD, gae, objective
from .sections import RESET_FAILED


def action(params, obs, route):
    """Deterministic normalized steering rate and acceleration."""
    return j.tanh(net(params["base"], obs, params["bank"], route))


def _value(params, x):
    # Fixed-route critic has no option boundaries or phase features.
    return ll_value(params, x, j.zeros(x.shape[:-1], j.int32), 0)


def _choose(on, a, b):
    def select(x, y):
        mask = on.reshape(on.shape + (1,) * (x.ndim - on.ndim))
        return j.where(mask, x, y)

    return jax.tree.map(select, a, b)


def build_collector(task, route, envs, steps, indices=None, *, probabilities=None):
    """Return start(key), collect(params, carry, remaining) for one map.

    Repeated eligible indices give proportional reset probabilities. Each lane
    resets on the first terminal tick. Trajectories can be joined along axis 1
    after per-map advantage computation. Report failed resets separately.
    """
    if route not in range(N) or envs < 1 or steps < 1:
        raise ValueError("invalid route or rollout size")
    weights = None
    if route:
        eligible = [
            i for i, t in enumerate(task.sections) if t["skill"] == SKILLS[route - 1]
        ]
        ids = np.asarray(eligible if indices is None else indices)
        if (
            ids.ndim != 1
            or not ids.size
            or ids.dtype.kind not in "iu"
            or not np.isin(ids, eligible).all()
        ):
            raise ValueError("expected eligible indices for the selected skill")
        choices = j.asarray(ids, j.int32)
        if probabilities is not None:
            w = np.asarray(probabilities, float)
            if w.shape != ids.shape or not np.isfinite(w).all() or np.any(w <= 0):
                raise ValueError("Expected positive per-section probabilities")
            weights = j.asarray(w / w.sum(), j.float32)
    elif indices is not None or probabilities is not None:
        raise ValueError("flat laps do not accept section indices")

    def reset(key):
        sample, spawn = jax.random.split(key)
        keys = jax.random.split(spawn, envs)
        if route:
            ids = jax.random.choice(sample, choices, (envs,), p=weights)
            return jax.vmap(task.reset)(keys, ids)
        return jax.vmap(task.reset)(keys)

    def failed(state):
        return (state.score.reason if route else state.reason) == RESET_FAILED

    @jax.jit
    def start(key):
        key, spawn = jax.random.split(key)
        return key, *reset(spawn)

    @jax.jit
    def collect(params, carry, remaining):
        def tick(carry, t):
            key, obs, state = carry
            key, noise, sim, spawn = jax.random.split(key, 4)
            active = t * envs + j.arange(envs) < remaining
            valid = active & ~failed(state)
            x = j.where(valid[:, None], obs, 0.0)
            mu = net(params["base"], x, params["bank"], route)
            u = mu + STD * jax.random.normal(noise, mu.shape)
            nx, ns, reward, done = jax.vmap(task.step)(
                jax.random.split(sim, envs), state, j.tanh(u)
            )
            nx, ns = _choose(valid, (nx, ns), (obs, state))
            restart = active & (done | ~valid)
            nx, ns = jax.lax.cond(
                restart.any(),
                lambda: _choose(restart, reset(spawn), (nx, ns)),
                lambda: (nx, ns),
            )
            row = {
                "x": x,
                "u": u,
                "old": -0.5 * j.sum(((u - mu) / STD) ** 2, -1),
                "v": _value(params, x),
                "r": j.where(valid, reward, 0.0),
                "done": valid & done,
                "valid": valid,
            }
            if weights is not None:
                row["reset_id"] = j.where(restart, ns.index, len(task.sections))
            return (key, nx, ns), row

        carry, batch = jax.lax.scan(tick, carry, j.arange(steps))
        _, last, state = carry
        bootstrap = _value(params, j.where(failed(state)[:, None], 0.0, last))
        valid = batch["valid"]
        batch["adv"] = gae(
            batch["r"],
            batch["v"],
            bootstrap,
            batch["done"],
            j.ones_like(batch["r"]),
            valid,
        )
        decisions = valid.sum()
        metrics = {
            "decisions": decisions,
            "episodes": batch["done"].sum(),
            "reward": batch["r"].sum() / j.maximum(decisions, 1),
            "reset_failed": j.clip(remaining, 0, envs * steps)
            - decisions
            + failed(state).sum(),
        }
        if weights is not None:
            metrics["starts"] = j.bincount(
                batch.pop("reset_id").reshape(-1), length=len(task.sections) + 1
            )[:-1]
        return carry, batch, metrics

    return start, collect


def build_update(params, route, lr, epochs, minibatches):
    """Only the selected actor weights and local critic have Adam state."""
    if route not in range(N) or lr <= 0 or epochs < 1 or minibatches < 1:
        raise ValueError("invalid fixed-route PPO settings")
    tx = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(lr, eps=1e-5))

    def trainable(p):
        actor = jax.tree.map(lambda x: x[route - 1], p["bank"]) if route else p["base"]
        return actor, p["ll"]

    @jax.jit
    def update(p, opt, batch, key):
        n = batch["r"].size
        if n % minibatches:
            raise ValueError("minibatches must divide the combined rollout size")
        data = jax.tree.map(lambda x: x.reshape((n,) + x.shape[2:]), batch)

        def merge(weights):
            actor, critic = weights
            if route:
                bank = jax.tree.map(
                    lambda x, a: x.at[route - 1].set(a), p["bank"], actor
                )
                return dict(p, bank=bank, ll=critic)
            return dict(p, base=actor, ll=critic)

        def loss(weights, b):
            policy = merge(weights)
            mu = net(policy["base"], b["x"], policy["bank"], route)
            logp = -0.5 * j.sum(((b["u"] - mu) / STD) ** 2, -1)
            return objective(logp, _value(policy, b["x"]), b, b["valid"])

        def apply(carry, b):
            weights, opt = carry
            value, grad = jax.value_and_grad(loss)(weights, b)
            delta, opt = tx.update(grad, opt, weights)
            return (optax.apply_updates(weights, delta), opt), value

        def step(carry, b):
            # Do not advance the Adam clock or decay moments on empty batches.
            return jax.lax.cond(
                b["valid"].any(), apply, lambda c, _: (c, j.float32(0)), carry, b
            )

        def epoch(carry, key):
            # Pack partial rollouts into full minibatches before padding.
            rank = j.where(data["valid"], jax.random.uniform(key, (n,)), 2.0)
            idx = j.argsort(rank).reshape(minibatches, -1)
            return jax.lax.scan(step, carry, jax.tree.map(lambda x: x[idx], data))

        (weights, opt), losses = jax.lax.scan(
            epoch, (trainable(p), opt), jax.random.split(key, epochs)
        )
        used = (data["valid"].sum() + n // minibatches - 1) // (n // minibatches)
        return merge(weights), opt, losses.sum() / j.maximum(1, used * epochs)

    return tx.init(trainable(params)), update
