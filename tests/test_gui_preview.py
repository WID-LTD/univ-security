import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

try:
    import numpy as np
    from PyQt6.QtCore import QPoint, Qt
    from PyQt6.QtGui import QImage, QPainter
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QApplication, QMessageBox
    from univ_security.gui import (CameraPreview, FaceEnrollWizard, FaceMeshWidget,
                                   FingerprintEnrollWizard, FingerprintHandWidget,
                                   FingerprintRow)
    from univ_security.vision import Detection
    from univ_security.lightstage import LightRingOverlay, LightStageOverlay, PATTERNS
    from univ_security.fingerprints import load_nicknames, set_nickname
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

    def test_white_light_ring_overlay_render(self):
        ring = LightRingOverlay()
        ring.resize(400, 300)
        img = QImage(400, 300, QImage.Format.Format_ARGB32)
        img.fill(0)
        p = QPainter(img)
        ring.render(p)
        p.end()
        self.assertEqual(img.pixelColor(200, 150).alpha(), 0)  # centre transparent
        edge = img.pixelColor(200, 18)
        self.assertGreater(edge.alpha(), 220)
        self.assertGreater(edge.red(), 230)
        self.assertGreater(edge.green(), 230)
        self.assertGreater(edge.blue(), 230)


@unittest.skipUnless(HAVE_GUI, "PyQt6 not available")
class FingerprintManagerUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_hand_has_ten_slots_and_plus_redo_icons_render(self):
        w = FingerprintHandWidget()
        w.resize(640, 380)
        w.set_state({"right-index-finger"}, {"right-index-finger": "Main"})
        slots = w.finger_slots()
        self.assertEqual(len(slots), 10)
        for name in ("left-thumb", "right-little-finger", "left-index-finger"):
            self.assertIn(name, slots)
        self.assertEqual(w.badge_state("right-index-finger"), "enrolled")
        self.assertEqual(w.badge_state("left-thumb"), "empty")
        img = QImage(640, 380, QImage.Format.Format_ARGB32)
        img.fill(0)
        p = QPainter(img)
        w.render(p)
        p.end()
        # Sample the badge disc away from the white plus/redo strokes.
        for name, enrolled in (("right-index-finger", True), ("left-thumb", False)):
            slot = slots[name]
            c, r = slot["badge_center"], slot["badge_radius"]
            col = img.pixelColor(int(c.x() + r * 0.62), int(c.y() + r * 0.55))
            if enrolled:
                self.assertGreater(col.red(), col.green())
                self.assertGreater(col.green(), col.blue())
            else:
                self.assertGreater(col.green(), col.red())
                self.assertGreater(col.green(), col.blue())
        # Clicking a finger emits its fprintd name.
        got = []
        w.fingerClicked.connect(got.append)
        w.show()
        self.app.processEvents()
        slot = slots["left-index-finger"]
        pt = slot["rect"].center()
        QTest.mouseClick(w, Qt.MouseButton.LeftButton, pos=QPoint(int(pt.x()), int(pt.y())))
        self.app.processEvents()
        self.assertEqual(got, ["left-index-finger"])
        w.close()

    def test_manager_rows_nicknames_badges_logs_and_16_stages(self):
        with tempfile.TemporaryDirectory() as td:
            env_path = Path(td) / "fingerprints.json"
            old_env = os.environ.get("UNIV_FINGERPRINT_NICKNAMES")
            os.environ["UNIV_FINGERPRINT_NICKNAMES"] = str(env_path)
            try:
                set_nickname("right-index-finger", "Main", env_path)
                fingers = ["right-index-finger", "left-thumb"]
                with mock.patch("univ_security.gui.QTimer.singleShot", return_value=None), \
                        mock.patch("univ_security.gui.enrolled_fingers", return_value=fingers), \
                        mock.patch("univ_security.gui.fingerprint_logs",
                                   return_value=["2026 line one fingerprint", "2026 line two"]):
                    dlg = FingerprintEnrollWizard(None, "tester")
                    dlg._refresh()
                    dlg._refresh_logs()
                    self.assertEqual(dlg._fingers, fingers)
                    self.assertEqual(dlg._nicknames.get("right-index-finger"), "Main")
                    self.assertEqual(dlg.hand.badge_state("right-index-finger"), "enrolled")
                    self.assertEqual(dlg.hand.badge_state("left-index-finger"), "empty")
                    self.assertEqual(len(dlg.findChildren(FingerprintRow)), 2)
                    self.assertIn("line one fingerprint", dlg.logs.toPlainText())
                    self.assertIn("2 matching line(s)", dlg.log_summary.text())
                    # Rename an enrolled finger and persist it.
                    with mock.patch("univ_security.gui.QInputDialog.getText",
                                    return_value=("Work", True)):
                        dlg._rename_finger("left-thumb")
                    self.assertEqual(load_nicknames(env_path)["left-thumb"], "Work")
                    self.assertEqual(dlg.hand._nicknames.get("left-thumb"), "Work")
                    # Delete icon triggers the confirmation, cancel keeps the finger.
                    dlg._refresh(keep_widget=True)
                    self.app.processEvents()
                    rows = {r.finger: r for r in dlg.findChildren(FingerprintRow)}
                    self.assertIn("left-thumb", rows)
                    self.assertIsNotNone(rows["left-thumb"].btn_delete)
                    self.assertIn("Remove", rows["left-thumb"].btn_delete.toolTip())
                    with mock.patch("univ_security.gui.QMessageBox.question",
                                    return_value=QMessageBox.StandardButton.No) as q:
                        rows["left-thumb"].btn_delete.click()
                        q.assert_called_once()
                    self.assertIsNone(dlg._finger_proc)
                    # 16-stage enrollment reporting (Goodix driver needs 16 samples).
                    dlg._finger_proc = "enroll"
                    dlg.stages = 0
                    for _ in range(16):
                        dlg._handle_line("Enroll result: enroll-stage-passed")
                    self.assertEqual(dlg.stages, 16)
                    self.assertEqual(dlg.progress.value(), 96)
                    self.assertIn("16", dlg.step_label.text())
                    dlg._handle_line("Enroll result: enroll-completed")
                    self.assertEqual(dlg.progress.value(), 100)
                    dlg._finger_proc = None
                    dlg.close()
            finally:
                if old_env is None:
                    os.environ.pop("UNIV_FINGERPRINT_NICKNAMES", None)
                else:
                    os.environ["UNIV_FINGERPRINT_NICKNAMES"] = old_env

    def test_dark_setup_preview_activates_max_brightness_and_ring(self):
        class FakeCam:
            def __init__(self, frame): self.frame = frame
            def read(self): return self.frame
        class FakeEngine:
            def detect_best(self, frame, thorough=False): return frame, [], "raw"
            def face_quality(self, frame, det): return {"luma": 8.0, "sharpness": 10.0, "size": 100.0}
            def face_mesh(self, frame, det): return None
        class FakeIllum:
            def __init__(self): self.value = 40; self.sets = []
            def get(self): return self.value
            def max_brightness(self): return 96000
            def set(self, v):
                self.value = v; self.sets.append(v); return True
        class FakeRing:
            started = 0
            stopped = 0
            def __init__(self): self.running = False
            def start(self, parent=None): FakeRing.started += 1; self.running = True
            def stop(self): FakeRing.stopped += 1; self.running = False
        fake_illum = FakeIllum()
        with mock.patch("univ_security.gui.QTimer.singleShot", return_value=None), \
                mock.patch("univ_security.gui.get_illumination", return_value=fake_illum), \
                mock.patch("univ_security.lightstage.LightRingOverlay", FakeRing):
            dlg = FaceEnrollWizard(None, "tester")
            dlg.phase = "preview"
            dlg.cam = FakeCam(np.full((480, 640, 3), 8, dtype=np.uint8))
            dlg.engine = FakeEngine()
            dlg._on_frame()
            self.assertTrue(dlg.dark_light_active)  # Activates on first dark frame now
            dlg._on_frame()
            self.assertTrue(dlg.dark_light_active)
            self.assertEqual(fake_illum.value, 96000)
            self.assertIn(96000, fake_illum.sets)
            self.assertEqual(FakeRing.started, 1)
            self.assertIn("Low light", dlg.step_label.text())
            dlg._deactivate_dark_light()
            self.assertEqual(fake_illum.value, 40)
            self.assertEqual(FakeRing.stopped, 1)
            dlg.timer.stop()
            dlg.preview.timer.stop()
            dlg.mesh.timer.stop()
            dlg.close()


if __name__ == "__main__":
    unittest.main()
