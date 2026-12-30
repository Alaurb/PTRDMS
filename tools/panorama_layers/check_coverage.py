"""Separate unmatched tilted box centres inside and outside the level image."""
import argparse
import csv
from collections import defaultdict
import json
import math
from pathlib import Path


def level_coordinates(longitude, elevation, yaw, fov, size):
    """Return front visibility and 0-based pixel centre coordinates, allowing overflow."""
    delta = math.radians(longitude - yaw)
    scale = math.tan(math.radians(fov / 2))
    if math.cos(delta) <= 1e-10 or abs(elevation) >= 90:
        return "outside", None, None
    x = math.tan(delta) / scale
    y = math.tan(math.radians(elevation)) / (math.cos(delta) * scale)
    state = "inside" if max(abs(x), abs(y)) <= 1 + 1e-10 else "outside"
    return state, (1+x)*size/2 - .5, (1-y)*size/2 - .5


def coverage(rows, folder):
    groups = defaultdict(list)
    for row in rows:
        if row["has_level"] == "0":
            groups[row["group_id"]].append(row)
    for group_id, group in groups.items():
        first = group[0]
        path = folder / Path(first["source"]).stem / "manifest.json"
        meta = json.loads(path.read_text(encoding="utf-8"))
        if first["sha256"] != meta["sha256"]:
            raise ValueError("Source and manifest mismatch")
        yaw = next(v["yaw_deg"] for v in meta["views"]
                   if v["side"] == first["side"] and v["pitch_deg"] == 0)
        values = [level_coordinates(float(r["longitude_deg"]), float(r["elevation_deg"]),
                                    yaw, meta["fov_deg"], meta["size"]) for r in group]
        state, x, y = values[0]
        if any(v[0] != state for v in values):
            state = "boundary"
        yield group_id, first["source"], first["side"], state, x, y


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    parser.add_argument("views_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.review.open(encoding="utf-8") as src, args.output.open("x", encoding="utf-8", newline="") as dst:
        writer = csv.writer(dst)
        writer.writerow(["group_id", "source", "side", "centre", "first_level_x", "first_level_y"])
        writer.writerows(coverage(csv.DictReader(src), args.views_root))
