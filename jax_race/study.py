"""Seed 42. Shared PPO prefix, independent section specialists and a frozen-bank selector."""

import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from .behavior_data import SMOKE, V4, _prepare_map, inventory, load_map
from .maps import SKILLS
from .multitrack import inventory as training_tracks
from .preview import OBS_DIM, FullLapEnv
from .run import digest, load
from .section_plan import apply_probes, catalog
from .sections import SectionEnv
from .zero_shot import TRACKS

ADD_TRAIN = ("pilot_3A_15", "pilot_3B_28", "pilot_3A_07", "pilot_3B_20", "pilot_3B_33")
ADD_SELECTION = ("pilot_3A_02", "pilot_3B_29", "round4_030")
OPS = (
    "prepare",
    "flat",
    "probe",
    "specialist",
    "assemble",
    "selector",
    "controls",
    "report",
)


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for row in rows for k in row))
        )
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def config(smoke):
    train = [
        m["map_id"] for m in training_tracks() if m["map_id"] != "hairpin_to_hairpin_02"
    ]
    return {
        "version": 1,
        "inventory": V4,
        "obs_dim": OBS_DIM,
        "seed": 42,
        "smoke": smoke,
        "commit": os.environ.get("JAX_RACE_COMMIT"),
        "train": [SMOKE] if smoke else train + list(ADD_TRAIN),
        "selection": ["round4_048"] if smoke else [*TRACKS, *ADD_SELECTION],
        "envs": 8 if smoke else 128,
        "epochs": 1 if smoke else 3,
        "lap_steps": 20 if smoke else 480,
        "section_steps": 10 if smoke else 120,
        "lap_minibatches": 2 if smoke else 48,
        "section_minibatches": 2 if smoke else 12,
        "fork": 320 if smoke else 3072000,
        "interval": 160 if smoke else 614400,
        "section_interval": 80 if smoke else 61440,
        "limits": {
            "flat": [1440, 1440],
            "specialist": [160, 160],
            "selector": [320, 320],
        }
        if smoke
        else {
            "flat": [12288000, 24576000],
            "specialist": [614400, 3072000],
            "selector": [6144000, 24576000],
        },
        "probes_per_section": 1 if smoke else 8,
        "starts_per_section": 1 if smoke else 4,
        "laps_per_map": 2 if smoke else 16,
    }


def prepare(root, source, smoke):
    cfg = config(smoke)
    data = root / "data"
    data.mkdir(parents=True, exist_ok=True)
    index = {m["map_id"]: m for m in inventory(source)}
    cfg["maps"] = {}
    for split in ("train", "selection"):
        for name in cfg[split]:
            row = index[name]
            if (
                row["split"] != split
                or row["panel"] != "balanced"
                or name in cfg["maps"]
            ):
                raise ValueError(f"Unexpected map in {split}: {name}")
            _prepare_map(source / "maps", data, row)
            cfg["maps"][name] = load_map(data, row["name"])[0]["signature"]
        rows = catalog(data, cfg[split], split)
        for skill in SKILLS:
            matches = [r for r in rows if r["skill"] == skill and r["eligible"]]
            if not matches:
                raise ValueError(f"Missing {split} examples of {skill}")
            print(
                split,
                skill,
                len(matches),
                "eligible sections,",
                len({r["cluster"] for r in matches}),
                "clusters",
            )
        write_json(root / f"{split}.json", rows)
        cfg[split + "_digest"] = digest((root / f"{split}.json").read_bytes())
    write_json(root / "config.json", cfg)


def settings(root):
    raw = (root / "config.json").read_bytes()
    cfg = json.loads(raw)
    expected = config(cfg["smoke"])
    if expected["commit"] is None:
        expected["commit"] = cfg["commit"]
    if any(cfg[k] != v for k, v in expected.items()):
        raise ValueError("Mismatched study protocol or commit")
    cfg["protocol"] = digest(raw)
    return cfg


def read_rows(root, cfg, split):
    raw = (root / f"{split}.json").read_bytes()
    if digest(raw) != cfg[split + "_digest"]:
        raise ValueError("Section inventory changed")
    return json.loads(raw)


def checkpoint(root, cfg, folder):
    p, meta = load(root / folder)
    if (
        meta["protocol"] != cfg["protocol"]
        or meta["seed"] != 42
        or meta["obs_dim"] != OBS_DIM
    ):
        raise ValueError(f"Wrong checkpoint for this run: {folder}")
    return p, meta


def fork(root, cfg):
    p, m = checkpoint(root, cfg, f"flat/checkpoints/{cfg['fork']}")
    if (
        m["mode"] != "flat"
        or m["decisions"] != cfg["fork"]
        or any(np.any(b) for _, b in p["bank"])
    ):
        raise ValueError("Expected the unadapted prefix")
    return p, m


def task_for(root, cfg, name, split, section):
    data = root / "data"
    track = "jr_" + name
    meta, sections, _ = load_map(data, track)
    if name not in cfg[split] or meta["signature"] != cfg["maps"][name]:
        raise ValueError(f"Unexpected map: {name}")
    if section:
        return SectionEnv(data, track, split, preview=True), sections
    return FullLapEnv(data, track, split), sections


def panels(root, cfg, split, skill=None):
    """Fixed paired starts per eligible section or per map, with no replacement of IDs."""
    from .study_eval import runner

    sections = skill is not None
    if not sections and split != "selection":
        raise ValueError("Full-lap evaluation uses selection maps")
    by_map = defaultdict(list)
    if sections:
        for r in read_rows(root, cfg, split):
            if r["eligible"] and (skill == "all" or r["skill"] == skill):
                by_map[r["map_id"]].append(r)
    for i, name in enumerate(cfg[split]):
        if sections and not by_map[name]:
            continue
        task, labels = task_for(root, cfg, name, split, sections)
        if sections:
            n = cfg["probes_per_section" if split == "train" else "starts_per_section"]
            entries = [r for r in by_map[name] for _ in range(n)]
            ids = [task.index(r["section_id"]) for r in entries]
            tags = [
                {
                    "map_id": name,
                    "section_id": r["section_id"],
                    "skill": r["skill"],
                    "cluster": r["cluster"],
                    "start": j % n,
                }
                for j, r in enumerate(entries)
            ]
        else:
            ids = cfg["laps_per_map"]
            tags = [{"map_id": name, "start": j} for j in range(ids)]
        run = runner(
            task,
            ids,
            (20042 if split == "train" else 10042) + i,
            0,
            sections=None if sections else labels,
        )
        yield tags, run


def evaluate(panel, params, route):
    rows = []
    for tags, run in panel:
        out = run(params, route)
        for i, tag in enumerate(tags):
            rows.append(
                {**tag, **{k: np.asarray(v[i]).tolist() for k, v in out.items()}}
            )
    if not rows:
        raise RuntimeError("No evaluation starts")
    return rows


def probe(root, cfg):
    base, parent = fork(root, cfg)
    by_id = defaultdict(list)
    rollout = []
    for tags, run in panels(root, cfg, "train", "all"):
        rows = evaluate([(tags, run)], base, 0)
        print("Backbone probe", tags[0]["map_id"], len(rows), "starts")
        for r in rows:
            by_id[r["section_id"]].append(r)
        rollout.extend(rows)
    results = {
        uid: {k: float(np.mean([r[k] for r in rows])) for k in ("success", "progress")}
        for uid, rows in by_id.items()
    }
    plan = apply_probes(read_rows(root, cfg, "train"), results)
    write_csv(root / "sampling.csv", plan)
    write_json(
        root / "sampling.json",
        {
            "parent": parent["sha256"],
            "protocol": cfg["protocol"],
            "probe_decisions": sum(r["decisions"] for r in rollout),
            "rows": plan,
        },
    )


def sampling(root, cfg, parent):
    raw = (root / "sampling.json").read_bytes()
    info = json.loads(raw)
    if (
        info["parent"] != parent["sha256"]
        or info["protocol"] != cfg["protocol"]
        or digest(raw) != json.loads((root / "probe.done").read_text())["sampling"]
    ):
        raise ValueError("Wrong backbone or changed sampling weights")
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=OPS)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=Path("../marl_race"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--route", type=int, choices=range(1, 6))
    args = parser.parse_args()
    op, root = args.op, args.root
    if (op == "specialist") != (args.route is not None) or (
        args.smoke and op != "prepare"
    ):
        parser.error("Only specialist requires --route. Only prepare takes --smoke.")
    stage = f"L{args.route}" if args.route else op
    marker = root / f"{stage}.done"
    if op == "prepare" and not (root / "config.json").exists():
        prepare(root, args.source, args.smoke)
    cfg = settings(root)
    if op == "prepare" and cfg["smoke"] != args.smoke:
        parser.error("Wrong run mode")
    if marker.exists():
        if json.loads(marker.read_text())["protocol"] != cfg["protocol"]:
            raise ValueError("Inconsistent completed stage")
        print("Already complete", stage)
        return
    requires = {
        "prepare": [],
        "flat": ["prepare"],
        "probe": ["flat"],
        "specialist": ["probe"],
        "assemble": [f"L{i}" for i in range(1, 6)],
        "selector": ["assemble"],
        "controls": ["assemble"],
        "report": ["selector", "controls"],
    }
    for other in requires[op]:
        if (
            json.loads((root / f"{other}.done").read_text())["protocol"]
            != cfg["protocol"]
        ):
            raise ValueError(f"Wrong prerequisite: {other}")
    result = {"protocol": cfg["protocol"]}
    if op == "probe":
        probe(root, cfg)
        result["sampling"] = digest((root / "sampling.json").read_bytes())
    elif op in ("flat", "specialist", "selector"):
        from .study_train import train

        train(root, cfg, op, args.route)
    elif op == "assemble":
        from .study_train import assemble

        assemble(root, cfg)
    elif op in ("controls", "report"):
        from .study_report import controls, report

        (controls if op == "controls" else report)(root, cfg)
    write_json(marker, result)
    print("PASS", stage, root)


if __name__ == "__main__":
    main()
