"""Selection-set controls and exact-budget checkpoint comparisons."""

import json
from collections import defaultdict
from statistics import fmean

from .maps import SKILLS
from .study import checkpoint, evaluate, panels, write_csv
from .study_metrics import summarize

DRIVERS = ("base", "L1", "L2", "L3", "L4", "L5")
ROUTES = (*DRIVERS, "random", "geometry")


def _usage(counts):
    total = sum(counts)
    if len(counts) != len(DRIVERS) or total <= 0 or min(counts) < 0:
        raise ValueError("Invalid route counts")
    return {
        "eval_decisions": total,
        **{f"share_{key}": n / total for key, n in zip(DRIVERS, counts)},
    }


def _summary(rows, section):
    info = summarize(rows, section)
    usage = _usage([sum(t) for t in zip(*(r["usage"] for r in rows), strict=True)])
    if usage["eval_decisions"] != sum(r["decisions"] for r in rows):
        raise ValueError("Usage and evaluation decisions disagree")
    return {"starts": len(rows), **info, **usage}


def _groups(rows, key):
    groups = defaultdict(list)
    for r in rows:
        groups[r[key]].append(r)
    return groups.items()


def controls(root, cfg):
    params, _ = checkpoint(root, cfg, "bank")
    for section in (False, True):
        policies = DRIVERS if section else ROUTES
        rows = defaultdict(list)
        # Reuse paired starts across policies before moving to the next raster.
        for panel in panels(root, cfg, "selection", "all" if section else None):
            for i, name in enumerate(policies):
                route = i if i < len(DRIVERS) else name
                for row in evaluate([panel], params, route):
                    rows[name, row.get("skill")].append(row)
        totals, detail = [], []
        key = "cluster" if section else "map_id"
        for name in policies:
            for skill in SKILLS if section else (None,):
                block = rows[name, skill]
                label = {"policy": name}
                if section:
                    label["skill"] = skill
                totals.append({**label, **_summary(block, section)})
                for group, part in _groups(block, key):
                    detail.append({**label, key: group, **_summary(part, section)})
        stem = "transfer" if section else "controls"
        write_csv(root / f"{stem}.csv", totals)
        write_csv(root / f"{stem}_by_{'cluster' if section else 'map'}.csv", detail)
        print(stem, len(totals), "comparisons")


def _load(path):
    return json.loads(path.read_text())


def _pairs(root, cfg, budget, probes):
    expected = {(m, i) for m in cfg["selection"] for i in range(cfg["laps_per_map"])}
    pair = {
        "training_decisions": budget,
        "probe_decisions": probes,
        "selector_including_probes": budget + probes,
    }
    starts = {}
    for name in ("flat", "selector"):
        rows = _load(root / name / "trials" / f"{budget}.json")
        indexed = {(r["map_id"], r["start"]): r for r in rows}
        if indexed.keys() != expected or len(indexed) != len(rows):
            raise ValueError(f"Unpaired or duplicate starts for {name} at {budget}")
        starts[name] = indexed
        pair.update({f"{name}_{k}": v for k, v in summarize(rows).items()})
    gains = []
    for key, flat in starts["flat"].items():
        selector = starts["selector"][key]
        if flat["success"] and selector["success"]:
            gains.append(100 * (1 - selector["seconds"] / flat["seconds"]))
    return {
        **pair,
        "selector_minus_flat_pp": 100
        * (pair["selector_success"] - pair["flat_success"]),
        "paired_successes": len(gains),
        "selector_faster_pct": fmean(gains) if gains else None,
    }


def report(root, cfg):
    bank = _load(root / "bank/run.json")
    probes = bank["probe_decisions"]
    bank_cost = cfg["fork"]
    summary, curves, budgets = [], [], {}
    skills = []
    for stage in ("flat", *DRIVERS[1:], "selector"):
        folder = root / stage
        result = _load(folder / "result.json")
        history = _load(folder / "history.json")
        offset = (
            0 if stage == "flat" else bank_cost if stage == "selector" else cfg["fork"]
        )
        local = [r["decisions"] for r in history]
        if (
            not local
            or local[0] <= 0
            or local != sorted(set(local))
            or result["selected_steps"] not in local
            or result["decisions"] != local[-1]
            or result["evaluation_decisions"] != sum(sum(r["usage"]) for r in history)
            or result["cumulative_decisions"] != offset + local[-1]
            or any(
                r["cumulative_decisions"] != offset + r["decisions"] for r in history
            )
        ):
            raise ValueError(f"Inconsistent training accounting for {stage}")
        budgets[stage] = {r["cumulative_decisions"] for r in history}
        if stage in DRIVERS:
            bank_cost += result["decisions"]
            skills.append((stage, result["decisions"], result["selected_steps"]))
        for event in history:
            metrics = {k: v for k, v in event.items() if k != "usage"}
            curves.append({"stage": stage, **metrics, **_usage(event["usage"])})
        summary.append(
            {
                "stage": stage,
                **{
                    k: result[k]
                    for k in (
                        "decisions",
                        "cumulative_decisions",
                        "selected_steps",
                        "evaluation_decisions",
                        "status",
                        "first_convergence",
                    )
                },
                **{
                    f"best_{k}": v
                    for k, v in result["validation"].items()
                    if k != "usage"
                },
            }
        )

    if (
        bank_cost != bank["cumulative_decisions"]
        or skills
        != [
            (f"L{r['route']}", r["decisions"], r["selected_steps"])
            for r in bank["skills"]
        ]
        or cfg["fork"] not in budgets["flat"]
        or probes != _load(root / "sampling.json")["probe_decisions"]
    ):
        raise ValueError("Wrong bank or probe cost")
    common = sorted(budgets["flat"] & budgets["selector"])
    if not common:
        raise ValueError("No equal-budget flat/selector checkpoints")
    matched = [_pairs(root, cfg, budget, probes) for budget in common]
    write_csv(root / "summary.csv", summary)
    write_csv(root / "curves.csv", curves)
    write_csv(root / "matched.csv", matched)
    print(
        "PASS",
        len(summary),
        "stages,",
        len(matched),
        "exact-budget comparisons;",
        bank_cost,
        "bank decisions plus",
        probes,
        "probe decisions",
    )
