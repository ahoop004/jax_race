"""One atomic optimizer + simulator snapshot per stage, separate from inference weights."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import numpy as np
from flax import serialization

from .run import save

RESUME = "resume.msgpack"


def _key_impls(carries):
    # Flax cannot serialize JAX's opaque PRNG dtype. Preserve its implementation too.
    return {
        name: str(jax.random.key_impl(key))
        for name, (key, _, _) in carries.items()
        if jax.dtypes.issubdtype(key.dtype, jax.dtypes.prng_key)
    }


def _plain(carries):
    return {
        name: (jax.random.key_data(key), obs, state)
        for name, (key, obs, state) in carries.items()
    }


def write_state(folder: Path, protocol, update, params, opt, carries, history, best):
    """Publish a complete training boundary only after the new file is flushed."""
    meta = {
        "version": 1,
        "protocol": protocol,
        "update": update,
        "history": history,
        "best": best,
        "keys": _key_impls(carries),
    }
    raw = serialization.to_bytes(
        {
            "metadata": json.dumps(meta, allow_nan=False),
            "state": jax.device_get((params, opt, _plain(carries))),
        }
    )
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as tmp:
        path = Path(tmp) / RESUME
        with path.open("wb") as stream:
            stream.write(hashlib.sha256(raw).digest())
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        path.replace(folder / RESUME)


def read_state(folder: Path, protocol, params_template, opt_template, start_for_name):
    """Restore trees using fresh stage and per-track carry templates."""
    path = folder / RESUME
    if not path.exists():
        return None
    with path.open("rb") as stream:
        checksum, raw = stream.read(32), stream.read()
    if hashlib.sha256(raw).digest() != checksum:
        raise ValueError("resume checksum mismatch")
    snapshot = serialization.msgpack_restore(raw)
    meta = json.loads(snapshot["metadata"])
    if meta["version"] != 1 or meta["protocol"] != protocol:
        raise ValueError("incompatible resume protocol")
    state = snapshot["state"]
    starts = {name: start_for_name(name) for name in state["2"]}
    if _key_impls(starts) != meta["keys"]:
        raise ValueError("incompatible resume PRNG")
    template = (params_template, opt_template, _plain(starts))
    restored = serialization.from_state_dict(template, state)

    def check(expected, actual):
        if (
            np.shape(expected) != np.shape(actual)
            or np.dtype(expected.dtype) != actual.dtype
        ):
            raise ValueError("incompatible resume shape or dtype")

    jax.tree.map(check, template, restored)
    params, opt, carries = jax.device_put(restored)
    for name, impl in meta["keys"].items():
        key, obs, sim = carries[name]
        carries[name] = (jax.random.wrap_key_data(key, impl=impl), obs, sim)
    return meta["update"], params, opt, carries, meta["history"], meta["best"]


def atomic_weights(path: Path, p, meta):
    """Publish run.save format once, accepting identical retries after interruption."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "checkpoint"
        save(staged, p, meta)
        if not path.exists():
            staged.rename(path)
        elif (
            json.loads((path / "run.json").read_text())
            != json.loads((staged / "run.json").read_text())
            or (path / "weights.msgpack").read_bytes()
            != (staged / "weights.msgpack").read_bytes()
        ):
            raise FileExistsError(f"conflicting checkpoint: {path}")
