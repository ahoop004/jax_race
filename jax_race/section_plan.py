"""Geometry-only section catalog and training-only backbone probe weights."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

from .behavior_data import LEVELS, SPLITS, load_map
from .maps import SKILLS

# Each tolerance applies separately in each window. Curvature is signed.
TOLERANCES = (0.02, 0.15, 0.30)  # 1/m, m, m/s


def _windows(section, profile):
    """Sample the approach, core and 10 m preview past the core, wrapping at the seam."""
    start, length = section["start_m"], section["length_m"]
    approach = 2 if section["skill"] == "A" else 4
    offsets = (
        np.linspace(-approach, 0, 20, endpoint=False),
        np.linspace(0, length, 51),
        length + np.linspace(0, 10, 51)[1:],
    )
    lap = profile[-1, 0]
    return tuple(
        np.stack(
            [
                np.interp((start + dx) % lap, profile[:, 0], col)
                for col in profile[:, 1:].T
            ]
        )
        for dx in offsets
    )


def _clusters(lengths, windows):
    """Complete linkage bounds every pair, even when two near matches form a chain."""
    if len(lengths) == 1:
        return [1]
    distance = pdist(np.log(lengths)[:, None]) / np.log(1.1)
    for region in zip(*windows):
        for values, tol in zip(np.stack(region).transpose(1, 0, 2), TOLERANCES):
            rms = pdist(values) / np.sqrt(values.shape[1])
            np.maximum(distance, rms / tol, out=distance)
    # Include boundary pairs despite roundoff in log differences.
    return fcluster(
        linkage(distance, method="complete"), 1 + 1e-12, criterion="distance"
    )


def _balance(rows):
    """Divide eligible mass equally at each level of severity, direction, cluster, section."""
    paths = [
        (row["severity_bin"], row["direction"], row["cluster"])
        for row in rows
        if row["eligible"]
    ]
    members = Counter(paths)
    directions = Counter(severity for severity, _ in {p[:2] for p in paths})
    clusters = Counter(p[:2] for p in members)
    for row in rows:
        if row["eligible"]:
            level, direction = row["severity_bin"], row["direction"]
            row["geometry_weight"] = 1.0 / (
                len(directions)
                * directions[level]
                * clusters[level, direction]
                * members[level, direction, row["cluster"]]
            )


def catalog(data: Path, names: list[str], split: str) -> list[dict]:
    """Build one isolated split from unprefixed map IDs, in stable section order."""
    if split not in SPLITS or not names or len(set(names)) != len(names):
        raise ValueError("Expected one split and unique map IDs")
    grouped = defaultdict(list)
    seen = set()
    for name in sorted(names):
        meta, sections, samples = load_map(data, "jr_" + name)
        if meta["split"] != split or meta["map_id"] != name:
            raise ValueError(f"Wrong map or split for {name}")
        lap = meta["length_m"]
        # Match the JAX environment's periodic, speed-capped reference profile.
        profile = np.vstack((samples, samples[0]))
        profile[-1, 0] = lap
        profile[:, 3] = np.minimum(profile[:, 3], 8.0)
        for section in sorted(sections, key=lambda s: s["section_id"]):
            skill, uid = section["skill"], section["section_id"]
            if not (
                uid
                and uid not in seen
                and skill in tuple(SKILLS)
                and section["severity_bin"] in LEVELS
                and section["direction"] in (None, "left", "right")
                and 0 <= section["start_m"] < lap
                and 0 < section["length_m"] < lap
            ):
                raise ValueError(f"Invalid or duplicate section {uid}")
            seen.add(uid)
            windows = _windows(section, profile)
            speeds = windows[1][2]
            delta = float(speeds[-1] - speeds[0]) * (-1 if skill == "B" else 1)
            row = {
                "map_id": name,
                "split": split,
                "section_id": uid,
                "skill": skill,
                "direction": section["direction"],
                "severity_bin": section["severity_bin"],
                "start_m": section["start_m"],
                "length_m": section["length_m"],
                "speed_delta": delta,
                "eligible": skill not in "AB" or delta >= 0.5,
                "geometry_weight": 0.0,
            }
            grouped[skill].append((row, windows))

    result = []
    for skill, items in grouped.items():
        rows, features = zip(*items)
        ids = _clusters([r["length_m"] for r in rows], features)
        for row, cluster in zip(rows, ids):
            row["cluster"] = f"{split}:{skill}:{cluster:05d}"
        _balance(rows)
        result.extend(rows)
    return result


def apply_probes(rows, results):
    """Mix geometry weights 50/50 with their weakness-weighted distribution per skill."""
    ids = {r["section_id"] for r in rows}
    if len(ids) != len(rows) or any(r["split"] != "train" for r in rows):
        raise ValueError("Expected unique training sections only")
    if set(results) != {r["section_id"] for r in rows if r["eligible"]}:
        raise ValueError("Probe IDs must match eligible training sections exactly")
    out, mass = [], Counter()
    for row in rows:
        success = progress = None
        weakness = 0.0
        if row["eligible"]:
            probe = results[row["section_id"]]
            success, progress = float(probe["success"]), float(probe["progress"])
            if not (0 <= success <= 1 and 0 <= progress <= 1):
                raise ValueError(f"Invalid probe values for {row['section_id']}")
            # The floor keeps perfect sections in the distribution even if all probes pass.
            weakness = 0.1 + 0.9 * (0.75 * (1 - success) + 0.25 * (1 - progress))
            mass[row["skill"]] += row["geometry_weight"] * weakness
        out.append(
            {
                **row,
                "weakness": weakness,
                "weight": 0.0,
                "backbone_success": success,
                "backbone_progress": progress,
            }
        )
    for row in out:
        if row["eligible"]:
            row["weight"] = (
                0.5
                * row["geometry_weight"]
                * (1 + row["weakness"] / mass[row["skill"]])
            )
    return out
