"""Training and budget accounting for the behavioral convergence study."""

import json
from collections import Counter, defaultdict
from time import perf_counter

import chex
import jax
import jax.numpy as j
import numpy as np

from . import manager_ppo, specialist_ppo
from .maps import SKILLS
from .policy import initialize
from .preview import OBS_DIM
from .run import digest
from .specialists import check_frozen
from .study import (
    checkpoint,
    evaluate,
    fork,
    panels,
    sampling,
    task_for,
    write_csv,
    write_json,
)
from .study_metrics import paired_windows, rank, status, summarize
from .study_state import atomic_weights, read_state, write_state


def schedule(names, masses, counts, u, active, seed):
    """Full laps cycle through maps. Specialists target shares of starts across maps."""
    if not masses:
        cycle, offset = divmod(u * active, len(names))
        rng = np.random.default_rng([seed, cycle])
        return list(rng.permutation(names)[offset : offset + active])
    # A short section can get many more resets per rollout than a long one.
    # Charge actual starts after collection. Reserve an estimated slot for
    # each pending dispatch so parallel collectors don't pile onto one map.
    served = Counter(counts)
    reserve = max(1, sum(counts.values()) / max(1, active * u))
    selected = []
    for _ in range(active):
        name = min(names, key=lambda n: (served[n] / masses[n], -masses[n], n))
        selected.append(name)
        served[name] += reserve
    return selected


class Collectors:
    """One persistent state per visited map. Merge only after per-map GAE."""

    def __init__(self, root, cfg, route, key, plan):
        self.root, self.cfg, self.route, self.key = root, cfg, route, key
        self.rows = defaultdict(list)
        self.masses = Counter()
        if plan:
            for r in plan:
                if r["skill"] == SKILLS[route - 1] and r["eligible"]:
                    self.rows[r["map_id"]].append(r)
                    self.masses[r["map_id"]] += r["weight"]
            if not np.isclose(sum(self.masses.values()), 1.0):
                raise ValueError("Sampling probability mass must be one per skill")
        self.names = sorted(self.rows) if plan else cfg["train"]
        self.active = max(n for n in (1, 2, 4) if n <= len(self.names))
        if cfg["envs"] % self.active or (not plan and len(self.names) % self.active):
            raise ValueError("Incomplete map schedule")
        self.width = cfg["envs"] // self.active
        self.steps = cfg["section_steps" if plan else "lap_steps"]
        self.functions = {}
        self.carries = {}

    def start(self, name):
        if name not in self.names:
            raise ValueError("Unrecognized resume map")
        section = bool(self.masses)
        task, _ = task_for(self.root, self.cfg, name, "train", section)
        if section:
            entries = self.rows[name]
            start, run = specialist_ppo.build_collector(
                task,
                self.route,
                self.width,
                self.steps,
                [task.index(r["section_id"]) for r in entries],
                probabilities=[r["weight"] for r in entries],
            )
        elif self.route == "selector":
            start, run = manager_ppo.build_collector(task, self.width, self.steps)
        else:
            start, run = specialist_ppo.build_collector(task, 0, self.width, self.steps)
        self.functions[name] = (run, task.ids if section else ())
        return start(jax.random.fold_in(self.key, self.names.index(name)))

    def collect(self, p, u, served):
        names = schedule(
            self.names, self.masses, served, u, self.active, self.cfg["seed"]
        )
        starts = Counter()
        batches, checks = [], []
        expected = self.width * self.steps
        for name in names:
            first = name not in self.carries
            if first:
                self.carries[name] = self.start(name)
            run, ids = self.functions[name]
            if first and self.masses:
                starts.update(ids[i] for i in np.asarray(self.carries[name][-1].index))
            chex.clear_trace_counter()
            self.carries[name], batch, m = run(p, self.carries[name], expected)
            batches.append(batch)
            checks.append(m)
        rewards = []
        for name, m in zip(names, jax.device_get(checks)):
            if m["reset_failed"] or m["decisions"] != expected:
                raise RuntimeError(f"Invalid rollout on {name}: {m}")
            rewards.append(float(m["reward"]))
            if self.masses:
                ids = self.functions[name][1]
                starts.update({ids[i]: int(v) for i, v in enumerate(m["starts"]) if v})
        merged = jax.tree.map(lambda *v: j.concatenate(v, axis=1), *batches)
        return merged, float(np.mean(rewards)), starts


def audit(eval_rows, section):
    return {
        **summarize(eval_rows, section),
        "usage": np.sum([r["usage"] for r in eval_rows], axis=0).tolist(),
        "eval_decisions": sum(r["decisions"] for r in eval_rows),
    }


def frozen_driver(parent, p):
    for group in ("base", "bank", "ll"):
        for a, b in zip(
            jax.tree.leaves(parent[group]), jax.tree.leaves(p[group]), strict=True
        ):
            np.testing.assert_array_equal(a, b, err_msg=f"Selector modified {group}")


def model_info(cfg, op, route, parent):
    return {
        "seed": cfg["seed"],
        "obs_dim": OBS_DIM,
        "protocol": cfg["protocol"],
        "mode": op,
        "route": route,
        "parent": parent,
    }


def train(root, cfg, op, route):
    section = op == "specialist"
    stage = f"L{route}" if section else op
    folder = root / stage
    skill = SKILLS[route - 1] if section else None
    minimum, limit = cfg["limits"][op]
    stride = cfg["section_interval" if section else "interval"]
    route = route or ("selector" if op == "selector" else 0)
    init, roll, opt_key = jax.random.split(
        jax.random.fold_in(
            jax.random.key(cfg["seed"]), 6 if route == "selector" else route
        ),
        3,
    )
    p = initialize(init, obs_dim=OBS_DIM)
    offset, parent_sha, plan = 0, None, None
    if section:
        parent, m = fork(root, cfg)
        offset, parent_sha = cfg["fork"], m["sha256"]
        plan = sampling(root, cfg, m)["rows"]
        p = {**parent, "ll": p["ll"]}
    elif op == "selector":
        parent, m = checkpoint(root, cfg, "bank")
        if m["mode"] != "bank" or m["parent"] != fork(root, cfg)[1]["sha256"]:
            raise ValueError("Unexpected selector source")
        p = parent
        offset, parent_sha = m["cumulative_decisions"], m["sha256"]
    info = model_info(cfg, op, route, parent_sha)
    if section:
        info.update(skill=skill, sampling=digest((root / "sampling.json").read_bytes()))
    identity = digest(json.dumps(info, sort_keys=True).encode())
    collectors = Collectors(root, cfg, route, roll, plan)
    batch_size = cfg["envs"] * collectors.steps
    if limit % batch_size or stride % batch_size or offset % batch_size:
        raise ValueError("Inexact study boundary")
    epochs = cfg["epochs"]
    if op == "selector":
        opt, update = manager_ppo.build_update(p, 3e-4, epochs, cfg["lap_minibatches"])
    else:
        opt, update = specialist_ppo.build_update(
            p,
            route,
            1e-4 if section else 3e-4,
            epochs,
            cfg["section_minibatches" if section else "lap_minibatches"],
        )
    restored = read_state(folder, identity, p, opt, collectors.start)
    begin, log, best = 0, [], None
    if restored:
        begin, p, opt, collectors.carries, log, best = restored
        print("Restored", stage, begin)
    eval_panel = list(panels(root, cfg, "selection", skill))
    if section and not restored:
        baseline = evaluate(eval_panel, parent, 0)
        write_json(folder / "baseline.json", audit(baseline, True))
    counts = Counter()
    served = Counter()
    source = {r["section_id"]: r["map_id"] for r in plan or []}

    def charge(starts):
        counts.update(starts)
        for uid, count in starts.items():
            served[source[uid]] += count

    for row in log:
        charge(row.get("starts", {}))
    history = [r["validation"] for r in log if "validation" in r]

    def publish(record):
        cost = record["cumulative_decisions"]
        atomic_weights(folder / "checkpoints" / str(cost), p, {**info, **record})
        write_json(folder / "history.json", history)
        write_csv(
            folder / "training.csv",
            [
                {k: v for k, v in row.items() if k not in ("validation", "starts")}
                for row in log
            ],
        )

    if restored:
        publish(history[-1])

    # Flat continues through the common budget grid even after its first
    # convergence confirmation, so no early budget needs extrapolation.
    def finished():
        return op != "flat" and history and history[-1]["status"] == "converged"

    for u in range(begin, limit // batch_size):
        if finished():
            break
        start = perf_counter()
        batch, reward, starts = collectors.collect(p, u, served)
        charge(starts)
        p, opt, loss = update(p, opt, batch, jax.random.fold_in(opt_key, u))
        if not np.isfinite([float(loss), reward]).all():
            raise FloatingPointError(f"Nonfinite {stage} update {u + 1}")
        steps = (u + 1) * batch_size
        cost = offset + steps
        row = {
            "update": u + 1,
            "decisions": steps,
            "cumulative_decisions": cost,
            "loss": float(loss),
            "reward": reward,
            "episodes": int(batch["done"].sum()),
            "training_s": perf_counter() - start,
        }
        if section:
            row["starts"] = dict(starts)
        if op == "selector":
            row["manager_choices"] = int(batch["valid"].sum())
        log.append(row)
        # Match the flat budget grid, even if specialist stopping moved
        # the bank boundary. Section checkpoints are on their own grid.
        if cost % stride and steps != limit and not (op == "selector" and u == 0):
            continue
        trials = evaluate(eval_panel, p, route)
        metrics = audit(trials, section)
        record = {"decisions": steps, "cumulative_decisions": cost, **metrics}
        if len(history) >= 5 and not cfg["smoke"]:
            prior = [
                json.loads(
                    (
                        folder / "trials" / f"{r['cumulative_decisions']}.json"
                    ).read_text()
                )
                for r in history[-5:]
            ]
            record.update(paired_windows([*prior, trials]))
        history.append(record)
        state = status(history, section) if steps >= minimum else "warming_up"
        if cfg["smoke"]:
            state = "smoke"
        elif steps == limit and state == "improving":
            state = "budget_exhausted"
        record["status"] = state
        row["validation"] = record
        if best is None or rank(metrics) > rank(best):
            best = record
        if section:
            check_frozen(parent, p, route)
        elif op == "selector":
            frozen_driver(parent, p)
        write_json(folder / "trials" / f"{cost}.json", trials)
        # A committed resume snapshot can always re-publish its own checkpoint.
        write_state(folder, identity, u + 1, p, opt, collectors.carries, log, best)
        publish(record)
        print(stage, json.dumps(record, allow_nan=False), flush=True)
    last = history[-1]
    if section:
        write_csv(
            folder / "exposure.csv",
            [
                {**r, "starts": counts[r["section_id"]]}
                for r in plan
                if r["skill"] == skill
            ],
        )
    result = {
        **info,
        "decisions": last["decisions"],
        "cumulative_decisions": last["cumulative_decisions"],
        "status": last["status"],
        "first_convergence": next(
            (r["cumulative_decisions"] for r in history if r["status"] == "converged"),
            None,
        ),
        "selected_steps": best["decisions"],
        "validation": best,
        "evaluation_decisions": sum(r["eval_decisions"] for r in history),
    }
    selected, _ = checkpoint(
        root, cfg, folder / "checkpoints" / str(best["cumulative_decisions"])
    )
    atomic_weights(folder / "best", selected, result)
    write_json(folder / "result.json", result)


def assemble(root, cfg):
    base, parent = fork(root, cfg)
    info = sampling(root, cfg, parent)
    bank = base["bank"]
    rows = []
    for i, skill in enumerate(SKILLS, 1):
        child, m = checkpoint(root, cfg, f"L{i}/best")
        if (
            m["parent"] != parent["sha256"]
            or m["mode"] != "specialist"
            or m["skill"] != skill
            or m["route"] != i
            or m["sampling"] != digest((root / "sampling.json").read_bytes())
            or not 0
            < m["selected_steps"]
            <= m["decisions"]
            <= cfg["limits"]["specialist"][1]
            or m["cumulative_decisions"] != cfg["fork"] + m["decisions"]
        ):
            raise ValueError(f"Wrong specialist L{i}")
        check_frozen(base, child, i)
        bank = jax.tree.map(
            lambda a, b, k=i - 1: a.at[k].set(b[k]), bank, child["bank"]
        )
        baseline = json.loads((root / f"L{i}" / "baseline.json").read_text())
        rows.append(
            {
                "route": i,
                "skill": skill,
                "decisions": m["decisions"],
                "selected_steps": m["selected_steps"],
                "baseline": baseline["success"],
                "success": m["validation"]["success"],
                "status": m["status"],
                "sha256": m["sha256"],
            }
        )
    cost = cfg["fork"] + sum(r["decisions"] for r in rows)
    atomic_weights(
        root / "bank",
        {**base, "bank": bank},
        {
            **model_info(cfg, "bank", None, parent["sha256"]),
            "cumulative_decisions": cost,
            "probe_decisions": info["probe_decisions"],
            "skills": rows,
        },
    )
    write_csv(root / "specialists.csv", rows)
