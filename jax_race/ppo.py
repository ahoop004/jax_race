"""Synchronous, fixed-duration discrete hierarchy. Both policies use one rollout snapshot."""

import jax
import jax.numpy as j
import optax

from .env import batched
from .policy import K, N, ll_value, net
from .specialization import log_probability, orthogonality, probabilities

GAMMA = 0.9995
LAM = 0.99
STD = 0.45


def gae(r, v, last, done, duration, valid):
    def backward(carry, inputs):
        adv, nv = carry
        reward, value, terminal, d, mask = inputs
        delta = reward + (~terminal) * GAMMA**d * nv - value
        a = delta + (~terminal) * (GAMMA * LAM) ** d * adv
        return (j.where(mask, a, adv), j.where(mask, value, nv)), j.where(mask, a, 0.0)

    return jax.lax.scan(
        backward,
        (j.zeros_like(last), last),
        (r, v, done, duration, valid),
        reverse=True,
    )[1]


def route(p, x, state, key, table, length, routing, deterministic=False, epsilon=0.0):
    logits = net(p["manager"], x)
    if routing == "anonymous":
        probs = probabilities(logits, epsilon)
        z = 1 + (
            j.argmax(probs, -1)
            if deterministic
            else jax.random.categorical(key, j.log(probs))
        )
        return z, log_probability(probs, z)
    if routing == "labels":
        z = table[
            j.floor((state.frenet_states[:, 0, 0] / length % 1) * len(table)).astype(
                j.int32
            )
            % len(table)
        ]
    elif routing == "learned":
        z = (
            j.argmax(logits, -1)
            if deterministic
            else jax.random.categorical(key, logits)
        )
    elif routing == "random":
        z = jax.random.randint(key, x.shape[:1], 0, N)
    else:
        z = j.full(x.shape[:1], 0 if routing == "base" else int(routing), dtype=j.int32)
    return z, -optax.softmax_cross_entropy_with_integer_labels(logits, z)


def collector(env, routing, table, macros, deterministic=False, frozen_driver=False):
    reset, step = batched(env)

    def collect(p, carry, epsilon=0.0):
        def macro(carry, _):
            key, x, state = carry
            key, choose = jax.random.split(key)
            z, old = route(
                p,
                x,
                state,
                choose,
                table,
                env.track.length,
                routing,
                deterministic,
                epsilon,
            )
            high = {"x": x, "z": z, "old": old, "v": net(p["hl"], x)[:, 0]}

            if routing == "anonymous":
                high["epsilon"] = j.full(old.shape, epsilon)

            def tick(carry, i):
                key, x, s, active = carry
                key, noise, sim = jax.random.split(key, 3)
                mean = net(p["base"], x, p["bank"], z)
                u = (
                    mean
                    if deterministic or frozen_driver
                    else mean + STD * jax.random.normal(noise, mean.shape)
                )
                nx, ns, r, d = step(jax.random.split(sim, len(x)), s, j.tanh(u))
                row = {
                    "x": x,
                    "z": z,
                    "old": -0.5 * j.sum(((u - mean) / STD) ** 2, -1),
                    "u": u,
                    "v": ll_value(p, x, z, i),
                    "r": j.where(active, r, 0.0),
                    "done": active & d,
                    "valid": active,
                    "phase": j.full(z.shape, i),
                    "collision": active & ns.collisions[:, 0],
                    "lap": active & (ns.num_laps[:, 0] >= 1) & ~ns.collisions[:, 0],
                    "s": s.frenet_states[:, 0, 0],
                    "speed": s.cartesian_states[:, 0, 3],
                }
                return (key, nx, ns, active & ~d), row

            (key, nx, ns, alive), low = jax.lax.scan(
                tick, (key, x, state, j.ones(len(x), bool)), j.arange(K)
            )
            # Padding after a terminal action never contributes to either objective.
            high.update(
                r=(low["r"] * GAMMA ** j.arange(K)[:, None]).sum(0),
                done=~alive,
                duration=low["valid"].sum(0),
                valid=j.ones_like(alive),
            )
            key, rkey = jax.random.split(key)

            def restart(_):
                fresh = reset(jax.random.split(rkey, len(x)))
                return jax.tree.map(
                    lambda v, w: j.where(
                        alive.reshape((len(x),) + (1,) * (v.ndim - 1)), v, w
                    ),
                    (nx, ns),
                    fresh,
                )

            nx, ns = jax.lax.cond(alive.all(), lambda _: (nx, ns), restart, None)
            return (key, nx, ns), (low, high)

        carry, (low, high) = jax.lax.scan(macro, carry, None, length=macros)
        low = jax.tree.map(lambda a: a.reshape((-1,) + a.shape[2:]), low)
        last = carry[1]
        low["adv"] = gae(
            low["r"],
            low["v"],
            ll_value(p, last, j.zeros(len(last), int), 0),
            low["done"],
            j.ones_like(low["r"]),
            low["valid"],
        )
        high["adv"] = gae(
            high["r"],
            high["v"],
            net(p["hl"], last)[:, 0],
            high["done"],
            high["duration"],
            high["valid"],
        )
        return carry, (low, high)

    return jax.jit(collect)


def objective(logp, value, b, mask):
    def avg(v):
        return j.sum(v * mask) / j.maximum(1, mask.sum())

    adv = b["adv"]
    target = adv + b["v"]
    adv = adv - avg(adv)
    norm = adv / j.sqrt(avg(adv**2) + 1e-8)
    ratio = j.exp(logp - b["old"])
    return -avg(j.minimum(ratio * norm, j.clip(ratio, 0.8, 1.2) * norm)) + 0.5 * avg(
        (value - target) ** 2
    )


def updater(mode, tx, epochs, minibatches):
    anonymous = mode.routing == "anonymous"

    def loss(p, lo, hi, used, weight):
        total = 0.0
        if "ll" in mode.train:
            mu = net(p["base"], lo["x"], p["bank"], lo["z"])
            logp = -0.5 * j.sum(((lo["u"] - mu) / STD) ** 2, -1)
            value = ll_value(p, lo["x"], lo["z"], lo["phase"][..., None])
            total += objective(logp, value, lo, lo["valid"])
        if anonymous:
            probs = probabilities(net(p["manager"], hi["x"]), hi["epsilon"][:, None])
            logp = log_probability(probs, hi["z"])
            total += objective(logp, net(p["hl"], hi["x"])[:, 0], hi, hi["valid"])
            total += weight * orthogonality(p["bank"], used)
        elif "hl" in mode.train:
            logits = net(p["manager"], hi["x"])
            logp = -optax.softmax_cross_entropy_with_integer_labels(logits, hi["z"])
            entropy = -j.sum(
                jax.nn.softmax(logits) * jax.nn.log_softmax(logits), -1
            ).mean()
            total += (
                objective(logp, net(p["hl"], hi["x"])[:, 0], hi, hi["valid"])
                - 0.01 * entropy
            )
        return total

    def batch(carry, data, weight):
        p, opt = carry
        lo = data[0]
        used = (jax.nn.one_hot(lo["z"], N) * lo["valid"][:, None]).sum(0)[1:] > 0
        val, g = jax.value_and_grad(loss)(p, *data, used, weight)
        if anonymous:
            updates, opt = tx.update(g, opt, p, used)
        else:
            updates, opt = tx.update(g, opt, p)
        updates["bank"] = jax.tree.map(
            lambda v: j.where(used[:, None, None], v, 0.0), updates["bank"]
        )
        return (optax.apply_updates(p, updates), opt), val

    def update(p, opt, traj, key, weight=0.0):
        def shuffle(b, k):
            n = b["r"].size
            idx = jax.random.permutation(k, n).reshape(minibatches, -1)
            return jax.tree.map(lambda a: a.reshape((n,) + a.shape[2:])[idx], b)

        def epoch(carry, key):
            samples = tuple(shuffle(b, k) for b, k in zip(traj, jax.random.split(key)))
            return jax.lax.scan(lambda c, d: batch(c, d, weight), carry, samples)

        (p, opt), losses = jax.lax.scan(epoch, (p, opt), jax.random.split(key, epochs))
        return p, opt, losses.mean()

    return jax.jit(update)
