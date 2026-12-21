"""Start-level validation reduced to equally weighted maps or section clusters."""

from collections import defaultdict
from math import isfinite
from statistics import fmean

from .preview import NO_PROGRESS, TIME_LIMIT
from .section_scoring import COLLISION, TIMEOUT


def summarize(rows, section=False):
    """Average starts per unit, then units per cluster, then clusters.

    A full-lap unit and its cluster are both the map. Section units are
    individual sections, so repeated starts cannot upweight one maneuver.
    Time and reference-relative pace condition on success at every level.
    """
    if not rows:
        raise ValueError("Empty evaluation panel")
    groups = defaultdict(lambda: defaultdict(list))
    maps = defaultdict(list)
    for row in rows:
        m = row["map_id"]
        cluster, unit = (row["cluster"], row["section_id"]) if section else (m, m)
        groups[cluster][unit].append(row)
        maps[m].append(row["success"])

    def metric(value, successful=False):
        means = []
        for units in groups.values():
            values = []
            for starts in units.values():
                xs = [float(value(r)) for r in starts if not successful or r["success"]]
                if xs:
                    values.append(fmean(xs))
            if values:
                means.append(fmean(values))
        return fmean(means) if means else None

    metrics = {
        "success": metric(lambda r: r["success"]),
        "progress": metric(lambda r: r["progress"]),
        "seconds": metric(lambda r: r["seconds"], successful=True),
        "pace": metric(lambda r: r["pace"], successful=True),
        "collision_rate": metric(lambda r: r["reason"] == COLLISION),
        "timeout_rate": metric(
            lambda r: r["reason"] in (TIMEOUT, NO_PROGRESS, TIME_LIMIT)
        ),
        "worst_map": min(fmean(values) for values in maps.values()),
    }
    if any(x is not None and not isfinite(x) for x in metrics.values()):
        raise ValueError("Non-finite evaluation metric")
    return metrics


def rank(metrics):
    """Keep the first checkpoint at a tied rank."""
    return metrics["success"], metrics["pace"] or 0.0, metrics["progress"]


def paired_windows(panels):
    """Fractional time gain, using only starts completed at all six checks."""
    if len(panels) != 6:
        raise ValueError("Need two windows of three paired panels")
    gains = []
    for rows in zip(*panels, strict=True):
        identities = {(r["map_id"], r.get("section_id"), r["start"]) for r in rows}
        if len(identities) != 1:
            raise ValueError("Changed evaluation starts")
        if all(r["success"] for r in rows):
            before = fmean(r["seconds"] for r in rows[:3])
            after = fmean(r["seconds"] for r in rows[3:])
            gains.append(1 - after / before)
    return {
        "paired_starts": len(gains),
        "paired_change": fmean(gains) if gains else None,
    }


def _window(rows, key):
    values = [r[key] for r in rows]
    mean = fmean(values)
    scale = mean if key == "pace" else 1.0
    return mean, max(abs(x - mean) for x in values) <= 0.03 * scale + 1e-12


def status(history, section=False):
    """Compare two consecutive three-evaluation windows after the caller's minimum.

    Success and progress are measured in absolute fractions. Pace changes
    are relative. A material loss is distinct from a below-target plateau.
    """
    if len(history) < 6:
        return "improving"
    earlier, recent = history[-6:-3], history[-3:]
    old, old_stable = _window(earlier, "success")
    new, new_stable = _window(recent, "success")
    threshold = 0.01 - 1e-12
    if old - new >= threshold:
        return "degraded"
    if new - old >= threshold or not (old_stable and new_stable):
        return "improving"

    # Avoid comparing unlike denominators when some checkpoints have no finishes.
    key = "pace" if new or old else "progress"
    if key == "pace" and not all(r["pace"] for r in history[-6:]):
        return "improving"
    before, stable_before = _window(earlier, key)
    after, stable_after = _window(recent, key)
    change = (after - before) / (before if key == "pace" else 1.0)
    paired = history[-1].get("paired_change")
    if change <= -threshold or (paired is not None and paired <= -threshold):
        return "degraded"
    if (
        change >= threshold
        or (paired is not None and paired >= threshold)
        or not (stable_before and stable_after)
    ):
        return "improving"

    # Guard against a later flat stretch after a substantial regression.
    for i in range(len(history) - 5):
        past = history[i : i + 3]
        success = fmean(r["success"] for r in past)
        if success > new + 0.03 + 1e-12:
            return "degraded"
        if abs(success - new) < threshold and all(r[key] is not None for r in past):
            previous = fmean(r[key] for r in past)
            tolerance = 0.03 * (previous if key == "pace" else 1.0)
            if previous - after > tolerance + 1e-12:
                return "degraded"

    meets_target = all(
        r["success"] >= 0.95 and (section or r["worst_map"] >= 0.90) for r in recent
    )
    return "converged" if meets_target else "plateaued"
