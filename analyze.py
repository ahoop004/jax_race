"""Aggregate completed Phase 1A runs without using W&B or a GPU."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def analyze(root):
    records = []
    groups = {}
    for path in sorted(root.glob("*/summary.json")):
        config = json.loads((path.parent / "config.json").read_text())
        if config["smoke"]:
            continue
        summary = json.loads(path.read_text())
        final = summary.pop("final")
        with (path.parent / "evaluation.csv").open() as f:
            history = list(csv.DictReader(f))
        mid = next(r for r in history if int(r["update"]) == 100)
        records.append(
            {
                **summary,
                "envs": config["envs"],
                "mid_completion": mid["clean_completion_rate"],
                "mid_lap_time_s": mid["lap_time_s"],
                **final,
            }
        )
        groups.setdefault(summary["configuration"], []).append(history)
    if not records:
        raise SystemExit("No completed full runs")
    print(f"{len(records)}/15 complete")
    with (root / "results.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for ax, metric, title in zip(
        axes.flat,
        [
            "normalized_progress",
            "clean_completion_rate",
            "lap_time_s",
            "collision_rate",
        ],
        [
            "Normalized progress",
            "Clean completion rate",
            "Successful lap time (s)",
            "Collision rate",
        ],
    ):
        for label, histories in groups.items():
            x = np.array([int(r["nominal_decisions"]) for r in histories[0]]) / 1e6
            ys = np.ma.masked_invalid(
                [[float(r[metric] or "nan") for r in h] for h in histories]
            )
            mean, std = ys.mean(axis=0), ys.std(axis=0)
            (line,) = ax.plot(x, mean, label=f"{label} (n={len(histories)})")
            ax.plot(x, ys.T, color=line.get_color(), alpha=0.2, lw=0.8)
            ax.fill_between(
                x, mean - std, mean + std, color=line.get_color(), alpha=0.1
            )
        ax.axvline(6.144, color="grey", linestyle="--")
        ax.set(xlabel="Nominal decisions (millions)", ylabel=title)
        if metric != "lap_time_s":
            ax.set_ylim(-0.02, 1.02)
    axes[0, 0].legend()
    fig.savefig(root / "convergence.png", dpi=160)
    plt.close(fig)
    fig, (time_ax, stable_ax) = plt.subplots(
        1, 2, figsize=(11, 4), layout="constrained"
    )
    ticks = []
    for label, histories in groups.items():
        color = f"C{ord(label) - ord('A')}"
        for i, h in enumerate(histories):
            time_ax.plot(
                [float(r["training_s"]) for r in h],
                [float(r["clean_completion_rate"]) for r in h],
                color=color,
                alpha=0.65,
                label=label if i == 0 else None,
            )
        scores = [r["stable_d95"] for r in records if r["configuration"] == label]
        valid = [s / 1e6 for s in scores if s is not None]
        if valid:
            stable_ax.scatter([len(ticks)] * len(valid), valid, color=color)
        ticks.append(f"{label}\n{len(valid)}/{len(scores)}")
    stable_ax.set_xticks(range(len(ticks)), ticks)
    stable_ax.set_xlim(-0.5, len(ticks) - 0.5)
    time_ax.set(xlabel="Training time (s)", ylabel="Clean completion rate")
    time_ax.legend()
    stable_ax.set(
        xlabel="Configuration and seeds reaching threshold",
        ylabel="Stable D95 (millions of nominal decisions)",
        ylim=(-0.1, 12.5),
    )
    fig.savefig(root / "efficiency.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    analyze(parser.parse_args().root)
