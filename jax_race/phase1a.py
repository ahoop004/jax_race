"""Phase 1A nominal-budget flat PPO sweep. Each task owns a fresh directory."""

import argparse
import csv
import json
import os
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import jax

from .convergence import evaluator, summarize
from .policy import K
from .run import options, run, save

SHAPES = {
    "A": (256, 48),
    "B": (512, 24),
    "C": (1024, 12),
    "D": (2048, 6),
    "E": (4096, 3),
}
TASKS = [(label, seed) for seed in (42, 43, 44) for label in SHAPES]
EVALS = (0, 5, *range(10, 201, 10))
METRICS = (
    "clean_completion_rate",
    "normalized_progress",
    "collision_rate",
    "lap_time_s",
)


def write_row(file, row):
    writer = csv.DictWriter(file, fieldnames=list(row))
    if file.tell() == 0:
        writer.writeheader()
    writer.writerow(row)
    file.flush()


class Monitor:
    def __init__(self, args, root, stack, tracker):
        self.args, self.root, self.tracker = args, root, tracker
        self.training = stack.enter_context((root / "training.csv").open("x"))
        self.evals = stack.enter_context((root / "evaluation.csv").open("x"))
        self.rows = []
        self.training_s = 0.0
        self.batch = args.envs * args.macros * K

    def start(self, env, p):
        self.evaluate = evaluator(env)
        self.record(0, p, 0)

    def update(self, n, p, actual, loss, seconds):
        self.training_s += seconds
        write_row(
            self.training,
            {
                "update": n,
                "nominal_decisions": n * self.batch,
                "decisions": actual,
                "optimizer_steps": n * self.args.epochs * self.args.minibatches,
                "loss": loss,
                "update_s": seconds,
                "training_s": self.training_s,
            },
        )
        if n in EVALS or n == self.args.updates:
            self.record(n, p, actual)

    def record(self, n, p, actual):
        nominal = n * self.batch
        start = perf_counter()
        metrics = self.evaluate(p)
        row = dict(
            update=n,
            nominal_decisions=nominal,
            decisions=actual,
            training_s=self.training_s,
            evaluation_s=perf_counter() - start,
            **metrics,
        )
        self.rows.append(row)
        write_row(self.evals, row)
        print("evaluation", json.dumps(row), flush=True)
        if n in (30, 100):
            path = self.root / "checkpoints" / str(nominal)
            meta = json.loads(json.dumps(vars(self.args), default=str))
            meta.update(
                out=str(path),
                updates=n,
                nominal_decisions=nominal,
                decisions=actual,
                cumulative_decisions=actual,
                routing="base",
                backend=jax.default_backend(),
                jax=jax.__version__,
                split="train",
                parent_sha256=None,
                usage=[actual, 0, 0, 0, 0, 0],
            )
            save(path, p, meta)
        if self.tracker is not None:
            self.tracker.log(
                {
                    "nominal_decisions": nominal,
                    **{
                        "eval/" + k: metrics[k]
                        for k in METRICS
                        if metrics[k] is not None
                    },
                },
                step=nominal,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=int, choices=range(len(TASKS)), required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--wandb", choices=["online", "offline", "disabled"], default="disabled"
    )
    parser.add_argument("--smoke", action="store_true")
    opts = parser.parse_args()
    label, seed = TASKS[opts.task]
    envs, macros = SHAPES[label]
    root = opts.root / f"{label}_{seed}"
    a = options().parse_args(
        ["flat", "jr_pilot_3C_38", "--out", str(root / "checkpoints" / "12288000")]
    )
    a.seed, a.envs, a.macros, a.updates, a.minibatches = seed, envs, macros, 200, 48
    if opts.smoke:
        a.envs, a.macros, a.updates, a.minibatches, a.limit = 2, 2, 2, 2, 13
        a.out = root / "checkpoints" / "smoke"
    elif a.envs * a.macros * K != 61440:
        raise ValueError("unexpected Phase 1A batch")
    root.mkdir(parents=True, exist_ok=False)
    config = json.loads(json.dumps(vars(a), default=str))
    config.update(
        configuration=label,
        eval_seed=10042,
        eval_episodes=64,
        smoke=opts.smoke,
        commit=os.getenv("JAX_RACE_COMMIT"),
        backend=jax.default_backend(),
        jax=jax.__version__,
    )
    (root / "config.json").write_text(json.dumps(config, indent=2))
    with ExitStack() as stack:
        tracker = None
        if opts.wandb != "disabled":
            import wandb

            tracker = stack.enter_context(
                wandb.init(
                    project=os.getenv("WANDB_PROJECT", "jax-race-phase1a"),
                    group=opts.root.name,
                    name=f"{label}-{a.envs}env-s{seed}",
                    job_type="smoke" if opts.smoke else "flat",
                    dir=str(root.resolve()),
                    mode=opts.wandb,
                    config=config,
                )
            )
            tracker.define_metric("nominal_decisions")
            tracker.define_metric("eval/*", step_metric="nominal_decisions")
        monitor = Monitor(a, root, stack, tracker)
        run(a, observer=monitor)
        summary = dict(
            configuration=label,
            seed=seed,
            **summarize(monitor.rows),
            final=monitor.rows[-1],
        )
        (root / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
