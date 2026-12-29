import unittest
from pathlib import Path

MODELS = Path(__file__).resolve().parent.parent / "models"
HAVE_MODELS = all((MODELS / f).exists() for f in ("yunet.onnx", "arcface_mbf.onnx", "minifasnet_v2.onnx"))

try:
    import numpy as np
    from univ_security.vision import FaceEngine
    from univ_security.platforms import LinuxIllumination
    HAVE_DEPS = True
except Exception:  # pragma: no cover - CI without heavy deps
    HAVE_DEPS = False


@unittest.skipUnless(HAVE_DEPS and HAVE_MODELS, "vision models/deps not available")
class VisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e = FaceEngine(MODELS)

    def test_simulated_variants_shapes(self):
        img = np.full((112, 112, 3), 128, dtype=np.uint8)
        variants = self.e.simulate_variants(img)
        tags = [t for t, _ in variants]
        self.assertIn("sim_dark", tags)
        self.assertIn("sim_glare_high", tags)
        self.assertIn("sim_glasses", tags)
        self.assertIn("sim_mask", tags)
        for _, v in variants:
            self.assertEqual(v.shape, (112, 112, 3))
            self.assertEqual(v.dtype, np.uint8)

    def test_real_image_roundtrip(self):
        # synthetic gray frame: detector must simply return a list (no exception)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        self.assertIsInstance(self.e.detect(frame), list)
        stats = self.e.luma_stats(frame)
        self.assertEqual(stats["mean"], 0.0)

    def test_luma_stats_clipping(self):
        white = np.full((480, 640, 3), 255, dtype=np.uint8)
        st = self.e.luma_stats(white)
        self.assertGreater(st["clipped"], 0.9)


class IlluminationTests(unittest.TestCase):
    @unittest.skipUnless(HAVE_DEPS, "deps missing")
    def test_boost_restores(self):
        ill = LinuxIllumination()
        if not ill.available():
            self.skipTest("no backlight device")
        before = ill.get()
        with ill.boost():
            pass
        self.assertEqual(ill.get(), before)


if __name__ == "__main__":
    unittest.main()
