"""Convert selected map-edit bundles without touching the source tree."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

SKILLS = "ABSTR"


def widths(xy, image, spec):
    # Trace both normals to the first occupied pixel, in metres.
    ox, oy, yaw = spec["origin"]
    res = spec["resolution"]
    c, s = np.cos(yaw), np.sin(yaw)
    uv = (xy - [ox, oy]) @ np.array([[c, -s], [s, c]]) / res
    tangent = np.roll(uv, -1, axis=0) - np.roll(uv, 1, axis=0)
    norm = np.linalg.norm(tangent, axis=1, keepdims=True)
    if np.any(norm < 1e-8):
        raise ValueError("degenerate centerline")
    normal = tangent[:, ::-1] * [-1, 1] / norm
    free = np.flipud(image) > 128
    h, w = free.shape
    out = []
    for sign in (1, -1):
        dist = np.zeros(len(xy))
        live = np.ones(len(xy), bool)
        for i in range(4 * (h + w)):
            x, y = np.floor(uv + sign * i * 0.25 * normal).astype(int).T
            live &= (
                (x >= 0)
                & (x < w)
                & (y >= 0)
                & (y < h)
                & free[y.clip(0, h - 1), x.clip(0, w - 1)]
            )
            if not live.any():
                break
            dist[live] = (i + 1) * res / 4
        if np.any(dist == 0):
            raise ValueError("centerline outside free space")
        out.append(dist)
    return np.column_stack(out)


def convert(root, row, dest):
    path = root / row["map_path"]
    name = "jr_" + row["map_id"]
    spec = yaml.safe_load(path.read_text())
    image = np.array(Image.open(path.with_name(spec["image"])).convert("L"))
    xy = np.loadtxt(
        path.with_name(path.stem + "_centerline.csv"),
        skiprows=1,
        usecols=(0, 1),
        delimiter=",",
    )
    if np.linalg.norm(xy[0] - xy[-1]) < 1e-6:
        xy = xy[:-1]
    if row.get("panel") == "circle":
        # The original circle uses gray unknown space on both sides of the
        # walls. Upstream treats gray as free, so keep only the road component.
        from scipy.ndimage import label

        regions, _ = label(image > 128)
        x, y = np.floor((xy[0] - spec["origin"][:2]) / spec["resolution"]).astype(int)
        region = regions[-1 - y, x]
        if not region:
            raise ValueError("circle centerline is occupied")
        image[regions != region] = 0
    length = np.linalg.norm(np.roll(xy, -1, axis=0) - xy, axis=1).sum()
    if not np.isclose(length, row["length_m"], rtol=0.002):
        raise ValueError("section geometry mismatch")
    data = np.column_stack((xy, widths(xy, image, spec)))
    target = dest / name
    target.mkdir(parents=True, exist_ok=False)
    Image.fromarray(image).save(target / (name + ".png"))
    (target / (name + ".yaml")).write_text(
        yaml.safe_dump(
            {
                "image": name + ".png",
                "resolution": spec["resolution"],
                "origin": spec["origin"],
            }
        )
    )
    np.savetxt(target / (name + "_centerline.csv"), data, delimiter=",")
    (target / "meta.json").write_text(
        json.dumps({k: row[k] for k in ("split", "map_id", "length_m")})
    )
    (target / "sections.json").write_text(json.dumps(row["sections"]))
    print(name, row["split"], round(length, 2))


def lookup(sections, length):
    # 5 cm bins. Priority for overlapping annotations is explicit and reproducible.
    bins = int(np.ceil(length / 0.05))
    pos = (np.arange(bins) + 0.5) * length / bins
    ids = np.zeros(bins, np.int32)
    for skill in reversed("RTSBA"):
        for seg in sections:
            if seg["skill"] == skill:
                ids[(pos - seg["start_m"]) % length < seg["length_m"]] = (
                    SKILLS.index(skill) + 1
                )
    return ids


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("ids", nargs="+")
    p.add_argument("--out", type=Path, default=Path("data"))
    args = p.parse_args()
    maps = {
        m["map_id"]: m
        for m in json.loads((args.root / "behavioral_sections.json").read_text())[
            "maps"
        ]
    }
    for name in args.ids:
        convert(args.root, maps[name], args.out)
