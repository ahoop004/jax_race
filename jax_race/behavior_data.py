"""Convert and verify V4 panels without importing Torch or initializing JAX."""

import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml

from .maps import SKILLS, convert

SPLITS = ("train", "selection", "final_test")
LEVELS = ("low", "medium", "high")
PANELS = ("smoke", "balanced", "single", "blend", "circle", "all")
SMOKE = "pilot_3C_38"
# V4 maps/skills/behavioral_sections.json also pins the all-panels curriculum.
V4 = "aee4f8837a0bc7e5aab6799f7d04d16e1b96bb2cb6c6e5d80823efa0c1736987"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def inventory(source):
    """Single source of split identities for section training and whole laps."""
    root = Path(source) / "maps"
    manifest = root / "skills/behavioral_sections.json"
    curriculum = root / "skills/curriculum.csv"
    data = json.loads(manifest.read_text())
    if digest(manifest) != V4 or digest(curriculum) != data["curriculum_sha256"]:
        raise ValueError("expected the pinned V4 section inventory and curriculum")
    labels = {m["map_path"]: m for m in data["maps"]}
    rows = []
    with curriculum.open(newline="") as f:
        for entry in csv.DictReader(f):
            path = entry["map"]
            panel = {"f110_single": "single", "f110_blend": "blend"}.get(
                entry["group"], "balanced"
            )
            section = labels.pop(path) if panel == "balanced" else {}
            if section and section["split"] != entry["split"]:
                raise ValueError(f"inconsistent split: {path}")
            rows.append(
                {
                    "map_id": Path(path).stem,
                    "panel": panel,
                    "map_path": f"skills/{path}",
                    "split": entry["split"],
                    "sections": section.get("sections", []),
                    "length_m": section.get("length_m", float(entry["length_m"])),
                    "centerline_sha256": entry["centerline_sha256"],
                    "profile_sha256": section.get("difficulty_csv_sha256"),
                }
            )
    circle = json.loads(
        (root / "circle_map/circle_map_characteristics.json").read_text()
    )
    rows.append(
        {
            "map_id": "circle_map",
            "panel": "circle",
            "map_path": "circle_map/circle_map.yaml",
            "split": "train",
            "sections": [],
            "length_m": circle["global_metrics"]["length_m"],
        }
    )
    if labels or len({r["map_id"] for r in rows}) != len(rows):
        raise ValueError("duplicate map ID or unassigned behavioral sections")
    for row in rows:
        row["name"] = "jr_" + row["map_id"]
    return rows


def sample_sections(rows, split, skill, n, seed=42, severity=None):
    """Draw with replacement, uniformly by severity, direction, map, then section."""
    if split not in SPLITS or skill not in tuple(SKILLS) or n < 1:
        raise ValueError("invalid split, skill or sample size")
    bins = {}
    for row in rows:
        if row["split"] != split:
            continue
        for s in row["sections"]:
            level = s["severity_bin"]
            if s["skill"] != skill or (severity is not None and level != severity):
                continue
            by_dir = bins.setdefault(level, {})
            maps = by_dir.setdefault(s["direction"], {})
            maps.setdefault(row["name"], []).append((row["name"], s))
    if not bins:
        raise ValueError(f"no eligible sections: {split}/{skill}/{severity}")
    rng = np.random.default_rng(seed)
    result = []
    for _ in range(n):
        group = bins
        for _ in range(3):
            group = tuple(group.values())[rng.integers(len(group))]
        result.append(group[rng.integers(len(group))])
    return result


def load_map(data, name):
    """Return metadata, V4 section rows and [s, curvature, width, speed] samples."""
    path = Path(data) / name
    meta = json.loads((path / "meta.json").read_text())
    if name != "jr_" + meta["map_id"] or meta["split"] not in SPLITS:
        raise ValueError(f"invalid map identity: {name}")
    required = {
        "profile.npy",
        "sections.json",
        f"{name}.png",
        f"{name}.yaml",
        f"{name}_centerline.csv",
    }
    if set(meta.get("checksums", {})) != required:
        raise ValueError(f"expected a behavioral cache for {name}")
    for file, expected in meta["checksums"].items():
        if digest(path / file) != expected:
            raise ValueError(f"changed cached asset: {name}/{file}")
    return (
        meta,
        json.loads((path / "sections.json").read_text()),
        np.load(path / "profile.npy"),
    )


def _prepare_map(root, data, row):
    path = root / row["map_path"]
    name = row["name"]
    spec = yaml.safe_load(path.read_text())
    if spec["origin"][2] != 0:
        raise ValueError(f"rotated raster: {path}")
    center = path.with_name(path.stem + "_centerline.csv")
    profile = path.with_name(path.stem + "_difficulty.csv")
    inputs = [path, path.with_name(spec["image"]), center, profile]
    hashes = {f.name: digest(f) for f in inputs}
    for file, field in ((center, "centerline_sha256"), (profile, "profile_sha256")):
        if row.get(field) and hashes[file.name] != row[field]:
            raise ValueError(f"changed V4 asset: {file}")
    if row["panel"] == "circle":
        hashes["converter"] = "circle-corridor-v1"
    signature = sha256(json.dumps([row, hashes], sort_keys=True).encode()).hexdigest()
    if (data / name).exists():
        meta, _, _ = load_map(data, name)
        if meta["signature"] != signature or any(
            meta[k] != row[k] for k in ("split", "panel", "length_m")
        ):
            raise ValueError(f"stale cache: {name}")
        return
    values = np.loadtxt(
        profile, delimiter=",", skiprows=1, usecols=(0, 3, 4, 5), ndmin=2
    )
    if not (
        len(values) >= 2
        and np.isfinite(values).all()
        and values[0, 0] == 0
        and (np.diff(values[:, 0]) > 0).all()
        and values[-1, 0] < row["length_m"]
        and (values[:, 2:] > 0).all()
    ):
        raise ValueError(f"invalid reference profile: {profile}")
    with TemporaryDirectory(dir=data) as tmp:
        convert(root, row, Path(tmp))
        folder = Path(tmp) / name
        np.save(folder / "profile.npy", values)
        meta = json.loads((folder / "meta.json").read_text())
        meta.update(
            panel=row["panel"],
            signature=signature,
            checksums={
                f.name: digest(f) for f in folder.iterdir() if f.name != "meta.json"
            },
        )
        (folder / "meta.json").write_text(json.dumps(meta))
        folder.rename(data / name)


def prepare(source, data, panel="smoke", split=None):
    """Prepare one panel and retain immutable split and section IDs for replay."""
    if panel not in PANELS or (split is not None and split not in SPLITS):
        raise ValueError("invalid panel or split")
    rows = [
        r
        for r in inventory(source)
        if (
            r["panel"] == panel
            or panel == "all"
            or (panel == "smoke" and r["map_id"] == SMOKE)
        )
        and (split is None or r["split"] == split)
    ]
    if not rows:
        raise ValueError(f"empty panel: {panel}/{split}")
    if panel == "smoke" and {s["skill"] for s in rows[0]["sections"]} != set(SKILLS):
        raise ValueError("smoke track must cover all five skills")
    data = Path(data)
    data.mkdir(parents=True, exist_ok=True)
    for row in rows:
        _prepare_map(Path(source) / "maps", data, row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="path to the marl_race checkout")
    parser.add_argument("--data", type=Path, default=Path("data/behavior"))
    parser.add_argument("--panel", choices=PANELS, default="smoke")
    parser.add_argument("--split", choices=SPLITS)
    args = parser.parse_args()
    rows = prepare(args.source, args.data, args.panel, args.split)
    print(
        f"Verified {len(rows)} maps and {sum(len(r['sections']) for r in rows)} sections"
    )
