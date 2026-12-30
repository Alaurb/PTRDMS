"""Group candidate repeat observations within ONE panorama, side and tilt experiment."""
import argparse
import csv
from pathlib import Path
from inspect_views import FIELDS, angle


def distance(a, b):
    def coords(r):
        return float(r["longitude_deg"]), float(r["elevation_deg"])
    radius = min(float(r["radius_deg"]) for r in (a, b))
    return angle(coords(a), coords(b)) / radius if radius > 0 else float("inf")


def group_views(rows, threshold=.65):
    """Greedy complete-link grouping. Each pitch may contribute at most one box."""
    if not 0 < threshold <= 1:
        raise ValueError("Use a threshold in (0, 1]")
    by_side = {}
    for r in rows:
        by_side.setdefault((r["sha256"], r["side"]), []).append(r)
    for items in by_side.values():
        groups = []
        for r in sorted(items, key=lambda v: -float(v["detector_confidence"])):
            options = [(max(distance(a, r) for a in g), j) for j, g in enumerate(groups)
                       if all(float(a["pitch_deg"]) != float(r["pitch_deg"]) for a in g)]
            best, index = min(options, default=(float("inf"), -1))
            if best <= threshold:
                groups[index].append(r)
            else:
                groups.append([r])
        yield from groups


def review(rows, threshold=.65):
    for i, group in enumerate(group_views(rows, threshold), 1):
        conflict = len({r["class_name"] for r in group}) > 1
        for r in group:
            yield dict(group_id=i, views=len(group), class_conflict=int(conflict),
                       has_level=int(any(float(a["pitch_deg"]) == 0 for a in group)), **r)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threshold", type=float, default=.65)
    args = parser.parse_args()
    with args.csv.open(encoding="utf-8") as src, args.output.open("x", encoding="utf-8", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=["group_id", "views", "class_conflict", "has_level"] + FIELDS)
        writer.writeheader()
        writer.writerows(review(csv.DictReader(src), args.threshold))
