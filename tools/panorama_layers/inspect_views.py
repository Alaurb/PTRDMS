"""Run PTRDMS on projected views, retaining source coordinates for overlap review."""
import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

from PIL import Image
from panorama_layers import panorama_pixel, pixel_rays

FIELDS = ("source sha256 side view pitch_deg x1 y1 x2 y2 class_name detector_confidence "
          "classifier_confidence pano_x pano_y longitude_deg elevation_deg radius_deg").split()


def angle(a, b):
    """Great-circle separation in degrees, including across the panorama seam."""
    lon1, lat1 = map(math.radians, a)
    lon2, lat2 = map(math.radians, b)
    s = (math.sin((lat1-lat2)/2)**2 +
         math.cos(lat1)*math.cos(lat2)*math.sin((lon1-lon2)/2)**2)
    return math.degrees(2*math.asin(math.sqrt(min(1., max(0., s)))))


def observation(m, view, det):
    n, fov = m["size"], m["fov_deg"]
    pitch, yaw = view["pitch_deg"], view["yaw_deg"]
    x1, y1, x2, y2 = det.bbox
    # YOLO uses continuous box edges. The projection grid indexes pixel centres.
    x, y = (x1+x2-1)/2, (y1+y2-1)/2

    def bearing(u, v):
        a, b, c = pixel_rays(u, v, n, fov, pitch)
        return ((yaw + math.degrees(math.atan2(a, c)) + 180) % 360 - 180,
                math.degrees(math.atan2(b, math.hypot(a, c))))

    lon, lat = bearing(x, y)
    radius = min(angle((lon, lat), bearing(u, v)) for u, v in
                 [(x1-.5, y), (x2-.5, y), (x, y1-.5), (x, y2-.5)])
    px, py = panorama_pixel(min(n-1, max(0, x)), min(n-1, max(0, y)), n, fov,
                            pitch, yaw, m["width"], m["height"])
    return dict(zip(FIELDS, [m["source"], m["sha256"], view["side"], view["file"], pitch,
                             *det.bbox, det.class_name, det.detector_confidence,
                             det.classifier_confidence, px, py, lon, lat, radius]))


def inspect(folder, model):
    m = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    counts, rows = {}, []
    for view in m["views"]:
        name = view["file"]
        if Path(name).name != name or name in counts:
            raise ValueError("Expected distinct local image names")
        with Image.open(folder / name) as image:
            if image.size != (m["size"], m["size"]):
                raise ValueError("Unexpected view dimensions")
            dets = model.detect(image.convert("RGB"))
        counts[name] = len(dets)
        rows.extend(observation(m, view, d) for d in dets)
    return counts, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backend", choices=["standard", "torch-replay"], default="standard")
    args = parser.parse_args()
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    paths = [args.models / f for f in ("tomato_detector.pt", "tomato_ripeness_classifier.pt")]
    hashes = {p.name: sha256(p.read_bytes()).hexdigest() for p in paths}
    if args.backend == "torch-replay":
        from torch_replay import build_replay
        model = build_replay(*paths)
    else:
        from ripeness_demo.detectors import build_detector
        model = build_detector("two-stage", detector_weights=paths[0], classifier_weights=paths[1],
                               confidence=.25, detector_imgsz=1280, classifier_imgsz=224,
                               brightness_gain=1.25)
    args.out.mkdir(parents=True, exist_ok=False)
    summary = dict(backend=args.backend, weights=hashes, confidence=.25, detector_size=1280,
                   classifier_size=224, brightness_gain=1.25, view_counts={})
    with (args.out / "observations.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for folder in args.folders:
            if folder.name in summary["view_counts"]:
                raise ValueError("Run each tilt setting separately with unique folder names")
            counts, rows = inspect(folder, model)
            summary["view_counts"][folder.name] = counts
            writer.writerows(rows)
            print(folder.name, counts, flush=True)
    (args.out / "run.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
