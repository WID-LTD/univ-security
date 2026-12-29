import unittest

try:
    import numpy as np
    from PyQt6.QtGui import QImage, QPainter
    from PyQt6.QtWidgets import QApplication
    from univ_security.gui import CameraPreview
    from univ_security.vision import Detection
    HAVE_GUI = True
except Exception:  # pragma: no cover - CI without PyQt6
    HAVE_GUI = False


@unittest.skipUnless(HAVE_GUI, "PyQt6 not available")
class PreviewRenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_all_simulation_phases_render(self):
        w = CameraPreview()
        w.resize(520, 380)
        det = Detection(180, 90, 220, 260, 0.95, np.array(
            [[250, 190], [380, 190], [315, 240], [260, 290], [370, 290]], dtype=np.float32))
        frame = np.full((480, 640, 3), 120, dtype=np.uint8)
        for phase in ("real", "glasses", "mask", "aging", "dark", "glare"):
            w.set_phase(phase)
            w.set_state("capturing")
            w.set_frame(frame, det, "Hold still")
            img = QImage(520, 380, QImage.Format.Format_ARGB32)
            img.fill(0)
            p = QPainter(img)
            w.render(p)
            p.end()
        # no face path
        w.set_frame(frame, None, "Position your face")
        img = QImage(520, 380, QImage.Format.Format_ARGB32)
        p = QPainter(img)
        w.render(p)
        p.end()


if __name__ == "__main__":
    unittest.main()
