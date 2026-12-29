import unittest

import cv2
import numpy as np

from univ_security.light_edit import apply_local_edits, gamma_lift, relight_face, sanitize_edits


class LightEditTests(unittest.TestCase):
    def test_local_edits_brighten_and_darken(self):
        frame = np.full((120, 160, 3), 100, dtype=np.uint8)
        out = apply_local_edits(frame, [
            {"x": 0.25, "y": 0.5, "radius": 0.15, "strength": 60},
            {"x": 0.75, "y": 0.5, "radius": 0.15, "strength": -60},
        ])
        self.assertGreater(int(out[60, 40, 1]), 130)
        self.assertLess(int(out[60, 120, 1]), 80)
        # centre is mostly untouched (well away from both points)
        self.assertAlmostEqual(int(out[60, 80, 1]), 100, delta=6)

    def test_sanitize_edits_clamps(self):
        out = sanitize_edits([{"x": 2, "y": -1, "radius": 5, "strength": 999}, "bad"])
        self.assertEqual(out, [{"x": 1.0, "y": 0.0, "radius": 0.8, "strength": 100.0}])

    def test_gamma_and_relight_rescue_very_dark_face(self):
        frame = np.full((240, 320, 3), 2, dtype=np.uint8)
        cv2.ellipse(frame, (160, 120), (46, 60), 0, 0, 360, (10, 12, 14), -1)
        lifted = gamma_lift(frame, 0.56)
        out, info = relight_face(lifted, (112, 55, 96, 130), target_luma=108,
                                 max_gain=6.0)
        core = out[85:155, 130:190]
        self.assertGreater(float(cv2.cvtColor(core, cv2.COLOR_BGR2GRAY).mean()), 70.0)
        self.assertGreater(info["gain"], 1.4)
        self.assertTrue(info["applied"])

    def test_relight_face_lifts_dark_face_and_tames_background(self):
        frame = np.full((240, 320, 3), 245, dtype=np.uint8)
        cv2.ellipse(frame, (160, 120), (48, 62), 0, 0, 360, (38, 42, 50), -1)
        out, info = relight_face(frame, (112, 55, 96, 130), target_luma=108)
        self.assertTrue(info["applied"])
        self.assertGreater(info["face_luma_before"], 30)
        self.assertGreater(info["face_luma_after"], 70)
        self.assertGreater(info["gain"], 1.4)
        self.assertGreater(info["background_tamed"], 0.0)
        # background corner is reduced while the face centre is lifted
        self.assertLess(int(out[10, 10, 1]), 180)
        self.assertGreater(int(out[120, 160, 1]), int(frame[120, 160, 1]) + 40)

    def test_gamma_lift_brightens_shadows(self):
        dark = np.full((16, 16, 3), 40, dtype=np.uint8)
        lifted = gamma_lift(dark)
        self.assertGreater(int(lifted.mean()), 80)


if __name__ == "__main__":
    unittest.main()
