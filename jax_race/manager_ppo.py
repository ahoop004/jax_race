"""Categorical PPO over a frozen backbone and five frozen LoRA drivers."""

import jax
import jax.numpy as j
import optax

from .policy import K, net
from .ppo import GAMMA, gae, objective
from .sections import RESET_FAILED
from .specialist_ppo import _choose, action


def _value(p, x):
    return net(p["hl"], x)[..., 0]


def _logp(logits, z):
    return -optax.softmax_cross_entropy_with_integer_labels(logits, z)


def build_collector(task, envs, steps):
    """Scan driving ticks. Emit one valid row at each option's final tick.

    Each lane starts a fresh option after a reset or rollout boundary. A short
    final option bootstraps from the next observation unless the lap ended.
    """
    if envs < 1 or steps < 1:
        raise ValueError("invalid rollout size")

    def reset(key):
        return jax.vmap(task.reset)(jax.random.split(key, envs))

    @jax.jit
    def start(key):
        key, spawn = jax.random.split(key)
        return key, *reset(spawn)

    @jax.jit
    def collect(p, carry, remaining):
        budget = j.clip(remaining, 0, steps * envs)

        def tick(loop, t):
            (key, obs, state), option, duration, total = loop
            key, sample, sim, spawn = jax.random.split(key, 4)
            index = t * envs + j.arange(envs)
            active = index < budget
            valid = active & (state.reason != RESET_FAILED)
            x = j.where(valid[:, None], obs, 0.0)
            fresh = valid & (duration == 0)

            def draw():
                logits = net(p["manager"], x)
                z = jax.random.categorical(sample, logits)
                new = {"x": x, "z": z, "old": _logp(logits, z), "v": _value(p, x)}
                return _choose(fresh, new, option)

            option = jax.lax.cond(fresh.any(), draw, lambda: option)
            u = action(p, x, option["z"])
            nx, ns, reward, done = jax.vmap(task.step)(
                jax.random.split(sim, envs), state, u
            )
            nx, ns = _choose(valid, (nx, ns), (obs, state))
            terminal = valid & done
            restart = active & (~valid | done)
            nx, ns = jax.lax.cond(
                restart.any(),
                lambda: _choose(restart, reset(spawn), (nx, ns)),
                lambda: (nx, ns),
            )
            reward = j.where(valid, reward, 0.0)
            total += GAMMA**duration * reward
            duration += valid
            end = valid & (done | (duration == K) | (index + envs >= budget))
            row = dict(
                option,
                valid=end,
                done=terminal,
                duration=j.where(end, duration, 0),
                r=j.where(end, total, 0.0),
            )
            return (
                (key, nx, ns),
                option,
                j.where(end, 0, duration),
                j.where(end, 0.0, total),
            ), (row, reward)

        zero = j.zeros(envs, j.float32)
        counts = j.zeros(envs, j.int32)
        empty = {"x": j.zeros_like(carry[1]), "z": counts, "old": zero, "v": zero}
        (carry, *_), (batch, rewards) = jax.lax.scan(
            tick, (carry, empty, counts, zero), j.arange(steps)
        )
        _, last, state = carry
        failed = state.reason == RESET_FAILED
        batch["adv"] = gae(
            batch["r"],
            batch["v"],
            _value(p, j.where(failed[:, None], 0.0, last)),
            batch["done"],
            batch["duration"],
            batch["valid"],
        )
        decisions = batch["duration"].sum()
        return (
            carry,
            batch,
            {
                "decisions": decisions,
                "episodes": batch["done"].sum(),
                "reward": rewards.sum() / j.maximum(decisions, 1),
                "reset_failed": budget - decisions + failed.sum(),
            },
        )

    return start, collect


def build_update(params, lr, epochs, minibatches):
    """Optimize only manager logits and the high-level value function."""
    if lr <= 0 or epochs < 1 or minibatches < 1:
        raise ValueError("invalid manager PPO settings")
    tx = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(lr, eps=1e-5))

    def trainable(p):
        return {k: p[k] for k in ("manager", "hl")}

    def loss(weights, b):
        logits = net(weights["manager"], b["x"])
        entropy = -j.sum(jax.nn.softmax(logits) * jax.nn.log_softmax(logits), -1)
        mask = b["valid"]
        mean_entropy = (entropy * mask).sum() / j.maximum(1, mask.sum())
        return (
            objective(_logp(logits, b["z"]), _value(weights, b["x"]), b, mask)
            - 0.01 * mean_entropy
        )

    def apply(carry, b):
        weights, opt = carry
        value, grad = jax.value_and_grad(loss)(weights, b)
        delta, opt = tx.update(grad, opt, weights)
        return (optax.apply_updates(weights, delta), opt), value

    @jax.jit
    def update(p, opt, batch, key):
        n = batch["valid"].size
        data = jax.tree.map(lambda x: x.reshape((n,) + x.shape[2:]), batch)

        def step(carry, indices):
            b = jax.tree.map(
                lambda x: x.at[indices].get(mode="fill", fill_value=0), data
            )
            return jax.lax.cond(
                b["valid"].any(), apply, lambda c, _: (c, j.float32(0)), carry, b
            )

        def epoch(carry, key):
            # Pack valid options first, then distribute them evenly by column.
            rank = j.where(data["valid"], jax.random.uniform(key, (n,)), 2.0)
            idx = j.pad(j.argsort(rank), (0, -n % minibatches), constant_values=n)
            return jax.lax.scan(step, carry, idx.reshape(-1, minibatches).T)

        (weights, opt), losses = jax.lax.scan(
            epoch, (trainable(p), opt), jax.random.split(key, epochs)
        )
        used = j.minimum(data["valid"].sum(), minibatches)
        return dict(p, **weights), opt, losses.sum() / j.maximum(1, used * epochs)

    return tx.init(trainable(params)), update
