import unittest

try:
    import numpy as np
    from PyQt6.QtGui import QImage, QPainter
    from PyQt6.QtWidgets import QApplication
    from univ_security.gui import CameraPreview, FaceMeshWidget
    from univ_security.vision import Detection
    from univ_security.lightstage import LightStageOverlay, PATTERNS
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

    def test_live_mesh_overlay_and_stage_render(self):
        w = CameraPreview()
        w.resize(520, 380)
        w.set_state("capturing")
        frame = np.full((480, 640, 3), 120, dtype=np.uint8)
        det = Detection(180, 90, 220, 260, 0.95, np.array(
            [[250, 190], [380, 190], [315, 240], [260, 290], [370, 290]], dtype=np.float32))
        pts = np.zeros((468, 3), dtype=np.float32)
        pts[:, 0] = np.linspace(220, 420, 468)
        pts[:, 1] = np.linspace(120, 360, 468)
        pts[:, 2] = np.linspace(-0.2, 0.2, 468)
        w.set_frame(frame, det, "")
        w.set_mesh(pts)
        img = QImage(520, 380, QImage.Format.Format_ARGB32)
        p = QPainter(img)
        w.render(p)
        p.end()
        mesh = FaceMeshWidget()
        mesh.resize(280, 320)
        mesh.set_state("scanning")
        mesh.set_live_mesh(pts)
        img2 = QImage(280, 320, QImage.Format.Format_ARGB32)
        p = QPainter(img2)
        mesh.render(p)
        p.end()
        overlay = LightStageOverlay()
        overlay.resize(160, 120)
        for name, _rgb, _dot in PATTERNS:
            overlay.set_pattern(name)
            img3 = QImage(160, 120, QImage.Format.Format_ARGB32)
            p = QPainter(img3)
            overlay.render(p)
            p.end()


if __name__ == "__main__":
    unittest.main()
