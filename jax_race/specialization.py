"""Unlabelled routing and regularization for the joint experiment."""

import math

import jax
import jax.numpy as j
import optax

from .policy import N


def schedule_coefficients(case, fraction):
    t = min(1.0, 2 * fraction)
    eps = 0.15 * (1 + math.cos(math.pi * t)) if case in ("J1", "J3") else 0.0
    weight = (
        0.001 * min(1.0, max(0.0, (fraction - 0.05) / 0.15))
        if case in ("J2", "J3")
        else 0.0
    )
    return eps, weight


def probabilities(logits, epsilon):
    # Keep the legacy checkpoint layout. Route 0 is available for evaluation only.
    return (1 - epsilon) * jax.nn.softmax(logits[..., 1:]) + epsilon / (N - 1)


def log_probability(probs, z):
    return j.log(
        j.maximum(j.take_along_axis(probs, (z - 1)[..., None], axis=-1)[..., 0], 1e-30)
    )


def similarities(bank):
    # Low rank only in the forward pass. The two small matrices are cheap to expand.
    values = []
    for a, b in bank:
        delta = (a @ b).reshape((N - 1, -1))
        unit = delta * jax.lax.rsqrt(j.sum(delta**2, axis=1, keepdims=True) + 1e-8)
        values.append(unit @ unit.T)
    return j.stack(values)


def orthogonality(bank, used):
    active = jax.tree.map(
        lambda x: j.where(used[:, None, None], x, jax.lax.stop_gradient(x)), bank
    )
    c = similarities(active)
    i, k = j.triu_indices(N - 1, 1)
    return j.mean(c[:, i, k] ** 2)


def joint_optimizer(lr):
    """Adam clock and moments for each adapter advance only on active minibatches."""
    adam = optax.adam(lr, eps=1e-5)
    clip = optax.clip_by_global_norm(0.5)

    def separate(p):
        return {k: v for k, v in p.items() if k != "bank"}, p["bank"]

    def init(p):
        rest, bank = separate(p)
        return adam.init(rest), jax.vmap(adam.init)(bank)

    def update(g, state, p, used):
        g = dict(
            g,
            bank=jax.tree.map(
                lambda x: j.where(used[:, None, None], x, 0.0), g["bank"]
            ),
        )
        g, _ = clip.update(g, clip.init(p))
        rest, bank = separate(g)
        other, s = adam.update(rest, state[0])

        def one(grad, old, on):
            u, new = adam.update(grad, old)
            return jax.tree.map(lambda x: j.where(on, x, 0.0), u), jax.tree.map(
                lambda a, b: j.where(on, a, b), new, old
            )

        u, bs = jax.vmap(one)(bank, state[1], used)
        return dict(other, bank=u), (s, bs)

    return optax.GradientTransformation(init, update)
