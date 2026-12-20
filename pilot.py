"""Smoke test the checkpoint graph on real maps. Deliberately tiny training budgets."""

import argparse
from pathlib import Path

import jax
import numpy as np

from jax_race.policy import MODES
from jax_race.run import load, options, run

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data")
    p.add_argument("--out", type=Path, default=Path("runs/pilot"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    for mode in [*MODES, "eval"]:
        source = "emergent" if mode == "eval" else MODES[mode].parents[0]
        track = "jr_round4_048" if mode == "eval" else "jr_pilot_3C_38"
        argv = [
            mode,
            track,
            "--data",
            args.data,
            "--out",
            str(args.out / mode),
            "--envs",
            "8",
            "--macros",
            "3",
            "--limit",
            "13",
            "--epochs",
            "2",
        ]
        if source:
            argv += ["--source", str(args.out / source)]
        result = run(options().parse_args(argv))
        if mode == "eval":
            assert len(result["episodes"]) == 8 and result["decisions"] <= 104
        elif source:
            params, _ = load(args.out / mode)
            old, _ = load(args.out / source)
            changed = {
                k
                for k in params
                if any(
                    not np.array_equal(x, y)
                    for x, y in zip(jax.tree.leaves(params[k]), jax.tree.leaves(old[k]))
                )
            }
            assert changed == set(MODES[mode].train), (changed, mode)
        print(mode, "OK", flush=True)
