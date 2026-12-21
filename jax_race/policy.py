"""Functional actor, routing and update permissions. Option zero bypasses LoRA."""

from dataclasses import dataclass

import jax
import jax.numpy as j
import optax

K = 5
N = 6


@dataclass(frozen=True)
class Mode:
    routing: str
    train: tuple
    parents: tuple


MODES = {
    "flat": Mode("base", ("base", "ll"), (None,)),
    "guided": Mode("labels", ("bank", "ll"), ("flat",)),
    "selector": Mode("learned", ("manager", "hl"), ("guided",)),
    "adapt": Mode("learned", ("manager", "hl", "bank", "ll"), ("guided",)),
    "joint": Mode("learned", ("manager", "hl", "bank", "base", "ll"), ("guided",)),
    "emergent": Mode("learned", ("manager", "hl", "bank", "base", "ll"), ("flat",)),
}


def initialize(key, width=128, rank=4, obs_dim=70):
    keys = iter(jax.random.split(key, 20))

    def mlp(n, out, scale=1.0):
        def w(a, b):
            return jax.random.normal(next(keys), (a, b)) / j.sqrt(a)

        return {
            "w1": w(n, width),
            "b1": j.zeros(width),
            "w2": w(width, width),
            "b2": j.zeros(width),
            "w3": w(width, out) * scale,
            "b3": j.zeros(out),
        }

    def factors(n):
        return (
            jax.random.normal(next(keys), (5, n, rank)) / j.sqrt(n),
            j.zeros((5, rank, width)),
        )

    return {
        "base": mlp(obs_dim, 2, 0.01),
        "bank": (factors(obs_dim), factors(width)),
        "manager": mlp(obs_dim, N, 0.01),
        "ll": mlp(obs_dim + N + 1, 1),
        "hl": mlp(obs_dim, 1),
    }


def net(p, x, bank=None, z=None):
    if bank is not None:
        z = j.asarray(z, j.int32)
    for i in (1, 2):
        h = x @ p[f"w{i}"] + p[f"b{i}"]
        if bank is not None:
            a, b = bank[i - 1]
            # alpha = rank. Gather each row's selected factors.
            idx = j.maximum(z - 1, 0)
            residual = j.einsum("...i,...ir,...ro->...o", x, a[idx], b[idx])
            h += j.where((z > 0)[..., None], residual, 0.0)
        x = j.tanh(h)
    return x @ p["w3"] + p["b3"]


def ll_value(p, x, z, phase):
    # Before a new routing decision, use a skill-independent boundary value.
    option = jax.nn.one_hot(z, N) * (phase != 0)
    return net(
        p["ll"], j.concatenate((x, option, j.ones_like(x[..., :1]) * phase / K), -1)
    )[..., 0]


def optimizer(params, mode, lr):
    labels = {k: "train" if k in mode.train else "freeze" for k in params}
    return optax.partition(
        {
            "train": optax.chain(
                optax.clip_by_global_norm(0.5), optax.adam(lr, eps=1e-5)
            ),
            "freeze": optax.set_to_zero(),
        },
        labels,
    )
