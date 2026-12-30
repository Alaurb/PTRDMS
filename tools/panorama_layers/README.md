# PTRDMS · Multi-pitch row views

Standalone offline experiment for level, stitched 2:1 equirectangular panoramas.
It generates three overlapping perspective images per aisle side. The existing
PTRDMS pipeline is unchanged. No detector, model weights or robot are needed.

## Run from the repository root

```sh
python3 -m pip install -r tools/panorama_layers/requirements.txt
python3 -m unittest discover -s tools/panorama_layers -v
python3 tools/panorama_layers/panorama_layers.py frame.jpg \
  --forward 82 --tilt 25 --size 1440 --fov 90 --out ../views25
python3 tools/panorama_layers/panorama_layers.py frame.jpg \
  --forward 82 --tilt 45 --size 1440 --fov 90 --out ../views45
```

Replace 82 with the image bearing of the forward direction along the aisle.
A panorama of width W has its centre at 0 degrees, and yaw increases rightward.
For a 0-based column x, use 360 × ((x + 0.5) / W − 0.5). Left and right are
forward − 90° and forward + 90° respectively. Reversing travel swaps the sides.
A single command can take multiple image paths with distinct stems if they
share the same forward direction. Re-estimate the heading after a turn.
Use level images as stored, without EXIF rotations.

The square views have equal horizontal and vertical fields of view (default 90°).
Pitch increases upward. The default tilt of 25° is a starting point for visual
inspection, not an optimized setting. Check the canopy and the camera mount
on representative images before choosing a tilt for a new site.

Each output subdirectory uses the input stem and must not already exist.
It contains six JPEGs, a labelled preview and a manifest with source SHA-256,
dimensions, assumed heading and each view's yaw and pitch. Keep these files
outside the public repository.

## Link a detection back to the panorama

From this tool directory, with the view coordinates restored to their original
resolution after detector resizing and padding:

```python
import json
from pathlib import Path
from panorama_layers import panorama_pixel

m = json.loads(Path("path/to/frame/manifest.json").read_text(encoding="utf-8"))
view = next(v for v in m["views"] if v["file"] == "left_up.jpg")
u, v = 719.5, 719.5  # example centre for a 1440 × 1440 view
x, y = panorama_pixel(u, v, m["size"], m["fov_deg"], view["pitch_deg"],
                      view["yaw_deg"], m["width"], m["height"])
```

Pixel centres are indexed from zero. Horizontal distances wrap across the
panorama seam. Use the source hash and returned coordinates to review overlapping
observations. Nearby centres alone cannot establish fruit identity. Do not sum
detections across views or interpret the three pitches as three height bins.

The optional scalar helper `plane_point` intersects a ray with an assumed
vertical plane perpendicular to the level side view. It returns (local offset
to the view's right, height) in metres, or None for a ray facing away from the
plane. The offset direction reverses between aisle sides. This approximation
requires a level camera and an independently justified plane distance. The CLI
does not estimate depth, robot pose, metric height, or a 3D map.

## Optional detection and within-frame overlap review

Run in a PTRDMS checkout. Install the repository's inference dependencies for
the default Ultralytics backend. The projection and grouping tests themselves
only need the lightweight requirements in this directory.

```sh
python3 tools/panorama_layers/inspect_views.py ../views25/*/ --out ../results25
python3 tools/panorama_layers/review_overlap.py ../results25/observations.csv ../results25/review.csv
```

Use separate output directories per tilt setting. Pass one directory per
original panorama per run. The standard backend uses the existing two-stage
detector and four-stage classifier (1280 and 224 pixels, confidence threshold
0.25, brightness gain 1.25). It reads the rendered JPEGs. This differs from
running on the original pipeline's in-memory cube faces. Use a matched level
view as the control. Each run records model hashes and per-view counts,
including views with no detections. Preserve the input manifests alongside
the results to trace the assumed yaw, pitch and field of view.

For offline reproduction with the two specific weights in the source audit,
append `--backend torch-replay` to the inspection command. This optional CPU
implementation was exercised with Python 3.10, PyTorch 2.5.1, torchvision
0.20.1 and OpenCV 4.11. It checks both pinned file digests before their
respective deserialization. Only use trusted repository weights. This is a
limited forward implementation for those files, not a general YOLO loader.
Small numerical deviations from the standard backend are expected.

### What a group means

- A row in observations.csv is one detection. Longitude and elevation are
  relative to the image, in degrees. Its radius is the smallest angular
  distance from the predicted centre to the four edge midpoints.
- Within one source hash and side, process detections in descending detector
  confidence. Assign to the closest compatible group, requiring a different
  pitch and a centre distance no larger than 0.65 times the smaller radius
  for **every** pair. Use great-circle distances to handle the panorama seam.
  The optional `--threshold` is a heuristic for review, not a fitted parameter.
- review.csv retains every box. Count distinct group_id values to count
  candidates. A group lacking a level match (has_level=0) needs inspection
  for false positives and missed associations. A class_conflict flag preserves
  disagreements rather than voting them away. No cross-frame matching occurs.
- Neither group count nor inter-view agreement is an accuracy metric. Verify
  identities, stages and false positives against independent annotations
  before estimating fruit counts or evaluating a ripeness map.

To check whether additional candidates lie outside the level view, run

```sh
python3 tools/panorama_layers/check_coverage.py ../results25/review.csv ../views25 ../results25/coverage.csv
```

The check projects each unmatched centre onto its own side's level camera.
Mixed groups are labelled boundary. Pixel coordinates refer to the group's
first observation. A centre outside the level frame does not establish that
the entire fruit was invisible. An inside centre does not prove a missed fruit.
