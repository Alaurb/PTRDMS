from types import SimpleNamespace
import unittest

from check_coverage import level_coordinates
from inspect_views import angle, observation
from review_overlap import group_views, review


def row(pitch, lon, source="a", side="left", label="immature"):
    return dict(sha256=source, side=side, pitch_deg=pitch, longitude_deg=lon,
                elevation_deg=0, radius_deg=1, detector_confidence=.7, class_name=label)


class ReviewTests(unittest.TestCase):
    def test_level_field(self):
        self.assertEqual(level_coordinates(-180, 0, 180, 90, 100)[0], "inside")
        self.assertEqual(level_coordinates(0, 0, 0, 90, 100), ("inside", 49.5, 49.5))
        self.assertEqual(level_coordinates(44, 44, 0, 90, 100)[0], "outside")
        self.assertEqual(level_coordinates(180, 0, 0, 90, 100)[0], "outside")

    def test_angular_distance(self):
        self.assertAlmostEqual(angle((179.9, 0), (-179.9, 0)), .2)
        self.assertAlmostEqual(angle((30, 90), (120, 90)), 0, places=6)

    def test_box_edges_to_pixel_centres(self):
        m = dict(size=100, fov_deg=90, width=2000, height=1000, source="test", sha256="a")
        v = dict(side="left", file="l.jpg", yaw_deg=0, pitch_deg=0)
        d = SimpleNamespace(bbox=(45, 45, 55, 55), class_name="mature",
                            detector_confidence=.8, classifier_confidence=.9)
        r = observation(m, v, d)
        self.assertAlmostEqual(r["pano_x"], 999.5)
        self.assertAlmostEqual(r["pano_y"], 499.5)
        self.assertAlmostEqual(r["radius_deg"], 5.710593, places=5)

    def test_separate_sources_sides_and_same_view(self):
        rows = [row(0, 0), row(0, .1), row(25, 0, source="b"), row(25, 0, side="right")]
        self.assertEqual(len(list(group_views(rows))), 4)

    def test_nontransitive_distance(self):
        rows = [row(25, 0), row(0, .5), row(-25, 1)]
        self.assertEqual([len(g) for g in group_views(rows)], [2, 1])

    def test_conflict_is_preserved(self):
        rows = [row(25, 179.9), row(0, -179.9, label="mature")]
        out = list(review(rows))
        self.assertEqual([r["group_id"] for r in out], [1, 1])
        self.assertTrue(all(r["class_conflict"] and r["has_level"] for r in out))
        self.assertEqual([r["class_name"] for r in out], ["immature", "mature"])

    def test_empty_and_invalid(self):
        self.assertEqual(list(review([])), [])
        with self.assertRaises(ValueError):
            list(review([], threshold=0))
