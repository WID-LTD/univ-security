import tempfile
import unittest
from pathlib import Path
from unittest import mock

MODELS = Path(__file__).resolve().parent.parent / "models"
HAVE_MODELS = all((MODELS / f).exists() for f in ("yunet.onnx", "arcface_mbf.onnx", "minifasnet_v2.onnx"))

try:
    import numpy as np
    from univ_security.vision import FaceEngine
    from univ_security.platforms import IlluminationLease, LinuxIllumination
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
    def _fake_backlight(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name) / "intel_backlight"
        d.mkdir()
        (d / "max_brightness").write_text("96000\n")
        (d / "brightness").write_text("120\n")
        return d

    def test_lazy_discovery_and_boost_restores(self):
        d = self._fake_backlight()
        ill = LinuxIllumination()
        # Nothing discovered at first (as when the daemon starts before i915).
        with mock.patch.object(LinuxIllumination, "_devices", return_value=[]):
            self.assertFalse(ill.available())
        # Device appears later: no reconstruction of LinuxIllumination needed.
        with mock.patch.object(LinuxIllumination, "_devices", return_value=[str(d)]):
            self.assertTrue(ill.available())
            self.assertEqual(ill.max_brightness(), 96000)
            self.assertEqual(ill.get(), 120)
            with ill.boost() as info:
                self.assertTrue(info["changed"])
                self.assertEqual(int((d / "brightness").read_text()), 96000)
            self.assertEqual(int((d / "brightness").read_text()), 120)

    def test_logind_fallback_when_sysfs_not_writable(self):
        d = self._fake_backlight()
        ill = LinuxIllumination()
        calls = []
        def fake_logind(name, value):
            calls.append((name, value))
            (d / "brightness").write_text(str(value))
            return True
        with mock.patch.object(LinuxIllumination, "_devices", return_value=[str(d)]), \
                mock.patch.object(LinuxIllumination, "_sysfs_writable", return_value=False), \
                mock.patch.object(LinuxIllumination, "_logind_set", side_effect=fake_logind):
            self.assertTrue(ill.available())
            self.assertTrue(ill.set(54321))
            self.assertEqual(calls, [("intel_backlight", 54321)])
            self.assertEqual(int((d / "brightness").read_text()), 54321)

    def test_illumination_lease_holds_until_restore(self):
        class FakeIllum:
            def __init__(self):
                self.value = 100
                self.sets = []
            def get(self): return self.value
            def max_brightness(self): return 1000
            def set(self, v):
                self.value = v; self.sets.append(v); return True
        fake = FakeIllum()
        lease = IlluminationLease(fake)
        self.assertTrue(lease.boost()["changed"])
        self.assertTrue(lease.boost()["changed"])  # no second write while held
        self.assertEqual(fake.sets, [1000])
        lease.restore()
        lease.restore()
        self.assertEqual(fake.sets, [1000, 100])
        self.assertEqual(fake.value, 100)


if __name__ == "__main__":
    unittest.main()
