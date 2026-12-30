import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from PIL import Image
from panorama_layers import render, project, plane_point, panorama_pixel


class Reprojection(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((100, 200))
        self.rgb = np.stack((x,y,x),axis=2).astype('uint8')

    def test_axes(self):
        for yaw, col in ((-90, 49.5), (0, 99.5), (90, 149.5)):
            face = np.array(render(self.rgb, yaw, 0, 65))
            self.assertAlmostEqual(float(face[32,32,0]), col, delta=0.51)
            self.assertGreater(face[32,50,0],face[32,12,0])
            self.assertGreater(face[50,32,1],face[12,32,1])

    def test_pitch(self):
        for pitch, row in ((45,24.5),(-45,74.5)):
            self.assertAlmostEqual(render(self.rgb,0,pitch,65).getpixel((32,32))[1],row,delta=.51)

    def test_seam(self):
        a = render(self.rgb,-180,0,65)
        self.assertAlmostEqual(a.getpixel((32,32))[0],99.5,delta=.51)
        np.testing.assert_array_equal(a,render(self.rgb,180,0,65))

    def test_poles(self):
        for pitch, row in ((90,0),(-90,99)):
            self.assertEqual(render(self.rgb,0,pitch,65).getpixel((32,32))[1],row)

    def test_overlap(self):
        # The same ray is at the centre of a tilted view and above centre at 0 deg.
        up = panorama_pixel(50, 50, 101, 90, 25, -8, 5760, 2880)
        row = 50 - 50.5 * math.tan(math.radians(25))
        level = panorama_pixel(50, row, 101, 90, 0, -8, 5760, 2880)
        np.testing.assert_allclose(up, level, atol=1e-8)
        np.testing.assert_allclose(up, (2751.5, 1039.5), atol=1e-8)

    def test_reverse_projection(self):
        for yaw, pitch in ((-80, 25), (12, -45), (150, 0)):
            face = render(self.rgb, yaw, pitch, 65)
            for u, v in ((16, 12), (32, 32), (41, 50)):
                xy = panorama_pixel(u, v, 65, 90, pitch, yaw, 200, 100)
                np.testing.assert_allclose(face.getpixel((u, v))[:2], xy, atol=.51)
        self.assertAlmostEqual(panorama_pixel(32, 32, 65, 90, 0, 180, 200, 100)[0], 199.5)
        with self.assertRaises(ValueError):
            panorama_pixel(-1, 32, 65, 90, 0, 10, 200, 100)

    def test_plane(self):
        for pitch,height in ((0,1),(45,1.375),(-45,.625)):
            self.assertAlmostEqual(plane_point(32,32,65,90,pitch,.375,1)[1],height)
        self.assertIsNone(plane_point(32,32,65,90,90,.375,1))

    def test_reject_invalid(self):
        with self.assertRaises(ValueError):
            render(self.rgb[:80], 0, 0, 65)
        with self.assertRaises(ValueError):
            render(self.rgb,0,0,65,180)

    def test_outputs(self):
        with TemporaryDirectory() as td:
            path = Path(td)/'frame.png'
            folder = Path(td)/'run'
            Image.fromarray(self.rgb).save(path)
            project(path,folder,90,64,90,25)
            meta = json.loads((folder/'manifest.json').read_text())
            self.assertEqual(len(meta['views']),6)
            self.assertEqual(meta['views'][1]['yaw_deg'],0)
            for v in meta['views']:
                with Image.open(folder/v['file']) as im:
                    self.assertEqual(im.size,(64,64))
            with self.assertRaises(FileExistsError):
                project(path,folder,90,64,90,25)


if __name__ == '__main__':
    unittest.main()
