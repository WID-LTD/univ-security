"""UNIV SECURITY — Light Lab: visual sunlight/exposure engineer & scenario recorder."""
from __future__ import annotations

import base64
import getpass
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PyQt6.QtCore import QRect, QTimer, Qt
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QGridLayout, QGroupBox,
                             QHBoxLayout, QLabel, QLineEdit, QListWidget, QMainWindow, QPushButton,
                             QScrollArea, QSlider, QSpinBox, QTableWidget, QTableWidgetItem,
                             QVBoxLayout, QWidget)

from . import APP_NAME, __version__
from .cli import request
from .config import MODELS_DIR
from .light_edit import apply_local_edits, gamma_lift, relight_face, sanitize_edits
from .platforms import Camera, find_camera
from .vision import FaceEngine, select_primary_face

BG = "#070b18"; CARD = "#0e1629"; CARD2 = "#121d35"; BORDER = "#1e2d4d"
TEXT = "#e6f1ff"; MUTED = "#8aa2c7"; ACCENT = "#22d3ee"; GREEN = "#34d399"
RED = "#f87171"; AMBER = "#fbbf24"
LOCAL_LOG_DIR = Path.home() / ".local/share/univ-security"
LOCAL_LOG = LOCAL_LOG_DIR / "light_lab.jsonl"


def classify_light(st: dict) -> str:
    mean = float(st.get("mean", 255.0))
    center = float(st.get("center", 255.0))
    p95 = float(st.get("p95", 255.0))
    clipped = float(st.get("clipped", 0.0))
    if mean < 65.0 or p95 < 72.0:
        return "dark"
    # Tiny specular highlights (a lamp, screen edge, glasses glint) are common in
    # dim/coloured scenes and must not turn the whole scene into "glare". Backlit
    # needs a genuinely dark face with a much brighter background; glare needs
    # highlights to dominate a substantial part of the scene.
    if center < 90.0 and (
            (mean - center) > 40.0 or
            (mean > 125.0 and clipped >= 0.05) or
            (p95 >= 248.0 and clipped >= 0.06)):
        return "backlit"
    if (mean > 210.0 or
            (p95 >= 250.0 and clipped >= 0.07) or
            (clipped >= 0.10 and mean >= 105.0)):
        return "glare"
    return "normal"


def is_backlit_raw(raw_st: dict, raw_face: float | None = None, roi_luma: float | None = None) -> bool:
    """True when the subject/face is dark because the background is much brighter."""
    if classify_light(raw_st) == "backlit":
        return True
    backdrop = (raw_st.get("clipped", 0.0) >= 0.05 or
                (raw_st.get("p95", 0.0) >= 248.0 and raw_st.get("clipped", 0.0) >= 0.025) or
                (raw_st.get("mean", 0.0) - min(raw_face if raw_face is not None else 255.0,
                                               roi_luma if roi_luma is not None else 255.0)) > 38.0)
    if raw_face is not None and raw_face < 95.0 and backdrop:
        return True
    if roi_luma is not None and roi_luma < 95.0 and backdrop:
        return True
    return False


class CameraView(QLabel):
    """Preview widget that lets the user drag-select the light-metering area."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.roi = None          # (x1, y1, x2, y2) in frame pixels
        self.on_roi = None       # callback(roi_or_None)
        self.mode = "point"      # "point" = dodge/burn light points, "roi" = metering box
        self.points: list[dict] = []
        self.selected = -1
        self.on_points_change = None
        self._drag_point = None
        self._drag_start = None
        self._disp_rect = None
        self._frame_w = 640
        self._frame_h = 480

    def _notify_points(self):
        if self.on_points_change:
            self.on_points_change()

    def set_display_rect(self, disp_rect, frame_w: int, frame_h: int) -> None:
        self._disp_rect = disp_rect
        self._frame_w, self._frame_h = frame_w, frame_h

    def _to_frame(self, pos) -> tuple[int, int] | None:
        if self._disp_rect is None:
            return None
        r = self._disp_rect
        x = pos.x() - r.x(); y = pos.y() - r.y()
        if x < 0 or y < 0 or x > r.width() or y > r.height():
            return None
        fx = int(max(0, min(self._frame_w - 1, x / max(1, r.width()) * self._frame_w)))
        fy = int(max(0, min(self._frame_h - 1, y / max(1, r.height()) * self._frame_h)))
        return fx, fy

    def mousePressEvent(self, event):
        pt = self._to_frame(event.position())
        if pt is not None and event.button() == Qt.MouseButton.LeftButton:
            if self.mode == "point":
                fx = max(0.0, min(1.0, pt[0] / max(1, self._frame_w)))
                fy = max(0.0, min(1.0, pt[1] / max(1, self._frame_h)))
                hit = -1
                for i, p in enumerate(self.points):
                    r = float(p.get("radius", 0.2))
                    if (p["x"] - fx) ** 2 + (p["y"] - fy) ** 2 <= max(0.08, r) ** 2:
                        hit = i
                        break
                if hit < 0 and len(self.points) < 12:
                    self.points.append({"x": fx, "y": fy, "radius": 0.22, "strength": 35.0})
                    hit = len(self.points) - 1
                if hit >= 0:
                    self.selected = hit
                    self._drag_point = hit
                    self._notify_points()
            else:
                self._drag_start = pt
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        pt = self._to_frame(event.position())
        if pt is not None and self._drag_point is not None:
            p = self.points[self._drag_point]
            p["x"] = max(0.0, min(1.0, pt[0] / max(1, self._frame_w)))
            p["y"] = max(0.0, min(1.0, pt[1] / max(1, self._frame_h)))
            self._notify_points()
        elif self._drag_start is not None and pt is not None:
            x1, y1 = self._drag_start; x2, y2 = pt
            x1, x2 = sorted((x1, x2)); y1, y2 = sorted((y1, y2))
            if x2 - x1 >= 8 and y2 - y1 >= 8:
                self.roi = (x1, y1, x2, y2)
                if self.on_roi:
                    self.on_roi(self.roi)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._drag_point is not None or self._drag_start is not None:
            self._drag_point = None
            if self._drag_start is not None:
                self._drag_start = None
                if self.roi and self.on_roi:
                    self.on_roi(self.roi)
            self._notify_points()
        super().mouseReleaseEvent(event)


class LightLab(QMainWindow):
    def __init__(self):
        super().__init__()
        self.user = getpass.getuser()
        self.setWindowTitle("UNIV SECURITY — Light Lab")
        self.resize(1240, 820)
        self.setStyleSheet(f"""
            QMainWindow, QWidget {{ background: {BG}; color: {TEXT}; font-size: 13px; }}
            QGroupBox {{ border: 1px solid {BORDER}; border-radius: 12px; margin-top: 14px;
                         padding: 12px 10px 10px 10px; font-weight: 700; }}
            QGroupBox::title {{ subcontrol-origin: margin; left: 12px; padding: 0 6px; color: {ACCENT}; }}
            QLabel#big {{ font-size: 20px; font-weight: 800; }}
            QLabel#muted {{ color: {MUTED}; }}
            QLabel#pill {{ background: {CARD2}; border: 1px solid {BORDER}; border-radius: 8px; padding: 5px 10px; }}
            QPushButton {{ background: {CARD2}; border: 1px solid {BORDER}; border-radius: 9px;
                          padding: 9px 12px; color: {TEXT}; font-weight: 600; }}
            QPushButton:hover {{ border-color: {ACCENT}; background: #172749; }}
            QPushButton#primary {{ background: #0e7490; border-color: {ACCENT}; color: white; }}
            QPushButton:disabled {{ color: #5b6b86; }}
            QSpinBox, QDoubleSpinBox, QLineEdit, QComboBox {{ background: #070d1c; border: 1px solid {BORDER};
                          border-radius: 7px; padding: 5px; color: {TEXT}; min-width: 74px; }}
            QTableWidget {{ background: #070d1c; border: 1px solid {BORDER}; border-radius: 8px;
                           gridline-color: {BORDER}; color: {TEXT}; }}
            QHeaderView::section {{ background: {CARD2}; color: {MUTED}; border: none; padding: 5px; }}
        """)
        self.engine: FaceEngine | None = None
        self.cam: Camera | None = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._on_tick)
        self.frame = None
        self._syncing = False
        self.slider_timer = QTimer(self)
        self.slider_timer.setSingleShot(True)
        self.slider_timer.timeout.connect(self._apply_from_sliders)
        self.stats: dict = {}
        self.face_luma = None
        self.face_size = 0
        self.det_count = 0
        self.snapshots: list[dict] = []
        self.last_test: dict | None = None
        self.last_test_ts = 0.0
        self._build_ui()
        QTimer.singleShot(100, self._init_camera)

    # ---------------- UI ----------------
    def _build_ui(self) -> None:
        root = QWidget(); self.setCentralWidget(root)
        outer = QHBoxLayout(root); outer.setContentsMargins(18, 14, 18, 14); outer.setSpacing(14)

        left = QVBoxLayout(); left.setSpacing(10)
        hdr = QLabel("Light Lab"); hdr.setObjectName("big")
        left.addWidget(hdr)
        sub = QLabel("Live camera preview with automatic face light-fix. If the face box is not found, drag a box around your face in the preview.")
        sub.setObjectName("muted"); sub.setWordWrap(True); left.addWidget(sub)
        self.preview = CameraView("Starting camera…")
        self.preview.mode = "roi"
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(640, 440)
        self.preview.setStyleSheet(f"background: #050914; border: 1px solid {BORDER}; border-radius: 12px;")
        self.preview.setCursor(Qt.CursorShape.CrossCursor)
        self.preview.on_roi = self._on_roi_changed
        self.preview.on_points_change = None
        left.addWidget(self.preview, 1)

        box_row = QHBoxLayout(); box_row.setSpacing(8)
        self.lbl_roi = QLabel("Face box: automatic (drag on preview to mark your face if needed).")
        self.lbl_roi.setObjectName("muted"); self.lbl_roi.setWordWrap(True)
        btn_clear_box = QPushButton("Clear box")
        btn_clear_box.clicked.connect(self._clear_roi)
        box_row.addWidget(self.lbl_roi, 1); box_row.addWidget(btn_clear_box)
        left.addLayout(box_row)

        meter = QHBoxLayout(); meter.setSpacing(10)
        self.lbl_class = QLabel("light: —"); self.lbl_class.setObjectName("pill")
        self.lbl_face = QLabel("face luma: —"); self.lbl_face.setObjectName("pill")
        self.lbl_clip = QLabel("clipped: —"); self.lbl_clip.setObjectName("pill")
        for w in (self.lbl_class, self.lbl_face, self.lbl_clip):
            meter.addWidget(w)
        meter.addStretch(1)
        left.addLayout(meter)
        self.lbl_rec = QLabel("recognition: not tested yet.")
        self.lbl_rec.setWordWrap(True)
        self.lbl_rec.setStyleSheet(f"background:{CARD2}; border:1px solid {BORDER}; border-radius:8px; padding:7px 10px; color:{MUTED}; font-weight:600;")
        left.addWidget(self.lbl_rec)
        self.status = QLabel("Camera: automatic exposure.")
        self.status.setObjectName("muted"); self.status.setWordWrap(True)
        left.addWidget(self.status)

        right_wrap = QWidget(); right_wrap.setFixedWidth(430)
        scroll = QScrollArea(); scroll.setWidgetResizable(True); scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidget(right_wrap)
        right = QVBoxLayout(right_wrap); right.setContentsMargins(0, 0, 6, 0); right.setSpacing(8)

        # ---- primary: automatic light fix --------------------------------
        fixg = QGroupBox("Light fix"); fv = QVBoxLayout(fixg); fv.setSpacing(8)
        self.chk_auto_fill = QCheckBox("Auto-fix light (brighten face, reduce bright background/reflection)")
        self.chk_auto_fill.setChecked(True)
        self.chk_auto_fill.stateChanged.connect(self._on_auto_fill_toggled)
        fv.addWidget(self.chk_auto_fill)
        trow = QHBoxLayout(); trow.addWidget(QLabel("Face brightness"))
        self.sl_fill_target = QSlider(Qt.Orientation.Horizontal)
        self.sl_fill_target.setRange(60, 160); self.sl_fill_target.setValue(105)
        self.lbl_fill_target = QLabel("105"); self.lbl_fill_target.setFixedWidth(40)
        self.sl_fill_target.valueChanged.connect(self._on_fill_target_changed)
        trow.addWidget(self.sl_fill_target, 1); trow.addWidget(self.lbl_fill_target); fv.addLayout(trow)
        brow = QHBoxLayout()
        self.btn_fix = QPushButton("Fix Light Now"); self.btn_fix.setObjectName("primary")
        self.btn_reset = QPushButton("Reset Camera")
        self.btn_fix.clicked.connect(lambda: self.auto_tune(start_sun=False))
        self.btn_reset.clicked.connect(self._set_auto)
        self.btn_tune = self.btn_fix; self.btn_auto = self.btn_reset
        brow.addWidget(self.btn_fix); brow.addWidget(self.btn_reset); fv.addLayout(brow)
        hint = QLabel("Fix Light Now finds the best exposure for your face automatically, sets the profile and tests recognition. If the face is missed, drag a box around it on the preview and try again.")
        hint.setObjectName("muted"); hint.setWordWrap(True); fv.addWidget(hint)
        right.addWidget(fixg)

        # ---- manual sliders (kept minimal) -------------------------------
        ctl = QGroupBox("Manual camera"); g = QGridLayout(ctl); g.setSpacing(8)
        self.sp_exp = QSpinBox(); self.sp_exp.setRange(9, 625); self.sp_exp.setValue(157)
        self.sp_gain = QSpinBox(); self.sp_gain.setRange(1, 8); self.sp_gain.setValue(1)
        self.sp_bright = QSpinBox(); self.sp_bright.setRange(-64, 64); self.sp_bright.setValue(0)
        self.sp_contrast = QSpinBox(); self.sp_contrast.setRange(0, 95); self.sp_contrast.setValue(0)
        self.sp_blc = QSpinBox(); self.sp_blc.setRange(0, 3); self.sp_blc.setValue(0)
        self.sp_lo = QSpinBox(); self.sp_lo.setRange(30, 160); self.sp_lo.setValue(85)
        self.sp_hi = QSpinBox(); self.sp_hi.setRange(100, 225); self.sp_hi.setValue(180)
        self.sliders: dict[str, QSlider] = {}
        for i, (name, key, spin) in enumerate((("Exposure (0.1 ms)", "Exposure (0.1 ms)", self.sp_exp),
                                               ("Brightness", "Brightness", self.sp_bright))):
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(spin.minimum(), spin.maximum())
            slider.setValue(spin.value())
            slider.setMinimumWidth(160)
            spin.setFixedWidth(72)
            self.sliders[key] = slider
            g.addWidget(QLabel(name), i, 0)
            g.addWidget(spin, i, 1)
            g.addWidget(slider, i, 2)
            self._link_spin_slider(spin, slider)
        g.setColumnStretch(2, 1)
        mhint = QLabel("Live sliders override the camera. Reset Camera returns to automatic exposure.")
        mhint.setObjectName("muted"); mhint.setWordWrap(True)
        g.addWidget(mhint, 2, 0, 1, 3)
        right.addWidget(ctl)

        # ---- snapshots ---------------------------------------------------
        snap = QGroupBox("Recognition & snapshots"); srow = QVBoxLayout(snap); srow.setSpacing(8)
        nrow = QHBoxLayout()
        nrow.addWidget(QLabel("Label")); self.ed_label = QLineEdit(); self.ed_label.setPlaceholderText("optional, e.g. sunlight 2pm")
        nrow.addWidget(self.ed_label, 1); srow.addLayout(nrow)
        sbtns = QHBoxLayout()
        b_test = QPushButton("Test Recognition Now")
        b_test.clicked.connect(self.test_recognition)
        b_save = QPushButton("Capture & Save Snapshot"); b_save.setObjectName("primary")
        b_save.clicked.connect(lambda: self.save_snapshot("manual"))
        sbtns.addWidget(b_test); sbtns.addWidget(b_save); srow.addLayout(sbtns)
        b_burst = QPushButton("Capture 3D Light Burst (brief screen colour/dots)")
        b_burst.clicked.connect(self.capture_light_burst)
        srow.addWidget(b_burst)
        self.lbl_burst = QLabel("")
        self.lbl_burst.setObjectName("muted"); self.lbl_burst.setWordWrap(True)
        srow.addWidget(self.lbl_burst)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Time", "Label", "Light", "Face", "Clip%", "Rec"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.verticalHeader().setVisible(False)
        self.table.setMinimumHeight(160)
        srow.addWidget(self.table)
        self.lbl_saved = QLabel(f"Snapshots: {LOCAL_LOG_DIR / 'snapshots'}")
        self.lbl_saved.setObjectName("muted"); self.lbl_saved.setWordWrap(True); srow.addWidget(self.lbl_saved)
        right.addWidget(snap)
        right.addStretch(1)

        outer.addLayout(left, 1); outer.addWidget(scroll, 0)

    # ---------------- camera / sampling ----------------
    def _init_camera(self) -> None:
        try:
            if self.engine is None:
                self.engine = FaceEngine(MODELS_DIR)
            self.cam = Camera(device=find_camera())
            self.cam.open()
            self.cam.set_auto()
            self.cam.grab(3)
            try:
                LOCAL_LOG_DIR.mkdir(parents=True, exist_ok=True)
            except Exception:
                pass
            self.timer.start(70)
        except Exception as exc:
            self.preview.setText(f"Camera unavailable: {exc}\nClose other apps using the webcam and reopen Light Lab.")
            self.status.setText(str(exc))

    def _on_auto_fill_toggled(self, *_):
        on = bool(self.chk_auto_fill.isChecked())
        self.last_test = None
        self.status.setText("Auto-fix ON — bright background is reduced and the face is brightened live." if on
                            else "Auto-fix OFF — showing the raw camera image.")

    def _on_fill_target_changed(self, value: int):
        if hasattr(self, "lbl_fill_target"):
            self.lbl_fill_target.setText(str(int(value)))
        self.last_test = None
        self.status.setText(f"Target face brightness: {int(value)}. Applied live to the auto-fix preview.")

    def _sample(self) -> tuple[np.ndarray | None, dict, object, float | None, dict]:
        if self.cam is None:
            return None, {}, None, None, {}
        raw = self.cam.read()
        if raw is None:
            return None, {}, None, None, {}
        raw_st = FaceEngine.luma_stats(raw)
        det_raw = None
        det_method = "none"
        face_luma_raw = None
        work_base = raw
        try:
            if self.engine is not None:
                work_base, dets, det_method = self.engine.detect_best(raw, thorough=False)
                det_raw = select_primary_face(dets, work_base.shape[1], work_base.shape[0]) if dets else None
                if det_raw is not None:
                    q0 = self.engine.face_quality(raw, det_raw)
                    face_luma_raw = float(q0.get("luma", 0.0))
        except Exception:
            det_raw = None
            work_base = raw
        frame = work_base if det_raw is not None else raw
        fill_info: dict = {}
        auto_on = hasattr(self, "chk_auto_fill") and self.chk_auto_fill.isChecked()
        if auto_on:
            try:
                target = float(self.sl_fill_target.value()) if hasattr(self, "sl_fill_target") else 105.0
                roi = getattr(self.preview, "roi", None)
                if det_raw is not None:
                    bbox = (det_raw.x, det_raw.y, det_raw.w, det_raw.h)
                elif roi:
                    bbox = (float(roi[0]), float(roi[1]), float(roi[2] - roi[0]), float(roi[3] - roi[1]))
                else:
                    bbox = None  # centred fallback when the detector cannot find the face
                frame, fill_info = relight_face(frame, bbox, target_luma=target, max_gain=3.4)
            except Exception:
                frame = raw
                fill_info = {}
        edits = self.preview.points if hasattr(self, "preview") and self.preview.points else None
        if edits:
            frame = apply_local_edits(frame, edits)
        st = FaceEngine.luma_stats(frame)
        det = det_raw
        fl = None
        try:
            if self.engine is not None:
                if det is None:
                    dets2 = self.engine.detect(frame)
                    if dets2:
                        det = select_primary_face(dets2, frame.shape[1], frame.shape[0])
                if det is not None:
                    q = self.engine.face_quality(frame, det)
                    fl = float(q.get("luma", 0.0))
        except Exception:
            pass
        info = {"raw_frame": raw, "raw_stats": raw_st, "raw_face_luma": face_luma_raw,
                "det_raw": det_raw, "detect_method": det_method, "fill": fill_info}
        return frame, st, det, fl, info

    # ---------------- slider / region helpers ----------------
    def _link_spin_slider(self, spin: QSpinBox, slider: QSlider) -> None:
        def from_slider(v):
            if self._syncing:
                return
            self._syncing = True
            spin.setValue(int(v))
            self._syncing = False
            self.slider_timer.start(70)

        def from_spin(v):
            if self._syncing:
                return
            self._syncing = True
            slider.setValue(int(v))
            self._syncing = False
            self.slider_timer.start(70)

        slider.valueChanged.connect(from_slider)
        spin.valueChanged.connect(from_spin)

    def _sync_controls(self, exposure=None, gain=None, brightness=None, contrast=None) -> None:
        self._syncing = True
        try:
            if exposure is not None:
                self.sp_exp.setValue(max(9, min(625, int(exposure))))
                if "Exposure (0.1 ms)" in self.sliders:
                    self.sliders["Exposure (0.1 ms)"].setValue(self.sp_exp.value())
            if gain is not None:
                self.sp_gain.setValue(max(1, min(8, int(gain))))
                if "Gain" in self.sliders:
                    self.sliders["Gain"].setValue(self.sp_gain.value())
            if brightness is not None:
                self.sp_bright.setValue(max(-64, min(64, int(brightness))))
                if "Brightness" in self.sliders:
                    self.sliders["Brightness"].setValue(self.sp_bright.value())
            if contrast is not None:
                self.sp_contrast.setValue(max(0, min(95, int(contrast))))
                if "Contrast" in self.sliders:
                    self.sliders["Contrast"].setValue(self.sp_contrast.value())
        finally:
            self._syncing = False

    def _apply_from_sliders(self) -> None:
        if self.cam is None:
            return
        self.sp_exp.setEnabled(False); self.sp_gain.setEnabled(False)
        exp, g = self.sp_exp.value(), self.sp_gain.value()
        br, ct, blc = self.sp_bright.value(), self.sp_contrast.value(), self.sp_blc.value()
        self.cam.set_manual(exposure=exp, gain=g)
        self.cam.v4l2_set(brightness=br, contrast=ct, saturation=64, backlight_compensation=blc)
        self.status.setText(f"Manual (sliders): exposure={exp} gain={g} brightness={br} contrast={ct} blc={blc}")

    def _on_roi_changed(self, roi) -> None:
        if roi:
            x1, y1, x2, y2 = roi
            self.lbl_roi.setText(f"Face box: {x2-x1}×{y2-y1} px at ({x1},{y1}) — auto-fix and Fix Light Now use this box.")
            self.last_test = None
        self.status.setText("Face box updated — auto-fix now brightens and meters inside this box.")

    def _clear_roi(self) -> None:
        self.preview.roi = None
        self.lbl_roi.setText("Face box: automatic (drag on preview to mark your face if needed).")
        self.last_test = None
        self.status.setText("Face box cleared — using automatic face detection.")

    def _on_tick(self) -> None:
        frame, st, det, fl, rinfo = self._sample()
        if frame is None:
            return
        raw_st = rinfo.get("raw_stats", {}) or st
        raw_fl = rinfo.get("raw_face_luma")
        fill = rinfo.get("fill") or {}
        self.last_fill = fill
        self.last_raw_stats = raw_st
        self.last_raw_face = raw_fl
        roi = self.preview.roi
        roi_raw_luma = None
        if roi:
            x1, y1, x2, y2 = roi
            crop = frame[y1:y2, x1:x2]
            if crop.size:
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                st = dict(st)
                st["center"] = float(gray.mean())
                st["p95"] = float(np.percentile(gray, 95))
                st["clipped"] = float((gray >= 250).mean())
                st["roi_mode"] = True
            rframe = rinfo.get("raw_frame")
            if rframe is not None:
                rcrop = rframe[y1:y2, x1:x2]
                if rcrop.size:
                    roi_raw_luma = float(cv2.cvtColor(rcrop, cv2.COLOR_BGR2GRAY).mean())
        self.frame, self.stats, self.face_luma = frame, st, fl
        self.face_size = int(det.w) if det is not None else 0
        cls = classify_light(dict(raw_st))
        if is_backlit_raw(raw_st, raw_fl, roi_raw_luma):
            cls = "backlit"
        if fl is not None and raw_fl is not None and raw_fl < 85 and fill.get("background_tamed"):
            cls = "backlit" if cls in ("normal", "glare") else cls
        color = {"dark": AMBER, "normal": GREEN, "glare": RED, "backlit": AMBER}[cls]
        self.lbl_class.setText(f"light: {cls.upper()}")
        self.lbl_class.setStyleSheet(f"background:{CARD2}; border:1px solid {color}; border-radius:8px; padding:5px 10px; color:{color}; font-weight:700;")
        if roi:
            rtxt = "" if roi_raw_luma is None else f" (raw {roi_raw_luma:.0f})"
            self.lbl_face.setText(f"area luma: {st['center']:.0f}{rtxt}")
        else:
            ftxt = "—" if fl is None else f"{fl:.0f}"
            if fl is not None and fill.get("applied") and fill.get("face_luma_before") is not None:
                ftxt += f" (raw {fill.get('face_luma_before'):.0f}, fill ×{fill.get('gain', 1):.1f})"
            elif raw_fl is not None and fl is not None and abs(raw_fl - fl) > 3:
                ftxt += f" (raw {raw_fl:.0f})"
            self.lbl_face.setText(f"face luma: {ftxt}")
        self.lbl_clip.setText(f"clipped: {st['clipped']*100:.1f}%")
        # preview annotation
        vis = frame.copy()
        if det is not None:
            x1, y1 = int(det.x), int(det.y); x2, y2 = int(det.x + det.w), int(det.y + det.h)
            col = (0, 220, 120) if cls == "normal" else ((60, 190, 250) if cls == "backlit" else ((60, 60, 240) if cls == "glare" else (60, 180, 240)))
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
            cv2.putText(vis, f"luma {fl:.0f}" if fl is not None else "face", (x1, max(18, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
        if roi:
            x1, y1, x2, y2 = roi
            cv2.rectangle(vis, (x1, y1), (x2, y2), (34, 211, 238), 2)
            cv2.putText(vis, "face box", (x1 + 4, min(vis.shape[0] - 6, y2 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (34, 211, 238), 1)
        vh, vw = vis.shape[:2]
        if fill.get("applied"):
            parts = [f"auto-fix x{fill.get('gain', 1):.2f}"]
            if fill.get("background_tamed", 0):
                parts.append(f"bg light -{int(round(fill['background_tamed'] * 100))}%")
            if fill.get("fallback"):
                parts.append("centre fallback")
            cv2.putText(vis, " · ".join(parts), (12, max(20, vh - 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 230, 130), 2)
        elif det is None:
            cv2.putText(vis, "No face found — centre your face / drag a box", (12, max(20, vh - 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60, 190, 250), 2)
        rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        img = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        pm = QPixmap.fromImage(img).scaled(self.preview.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                           Qt.TransformationMode.SmoothTransformation)
        self.preview.setPixmap(pm)
        xoff = max(0, (self.preview.width() - pm.width()) // 2)
        yoff = max(0, (self.preview.height() - pm.height()) // 2)
        self.preview.set_display_rect(QRect(xoff, yoff, pm.width(), pm.height()), w, h)

    def _apply_manual(self, exposure: int | None = None, gain: int | None = None,
                      brightness: int | None = None, contrast: int | None = None) -> None:
        if self.cam is None:
            return
        self._sync_controls(exposure=exposure, gain=gain, brightness=brightness, contrast=contrast)
        self.sp_exp.setEnabled(False); self.sp_gain.setEnabled(False)
        exp, g = self.sp_exp.value(), self.sp_gain.value()
        br, ct = self.sp_bright.value(), self.sp_contrast.value()
        self.cam.set_manual(exposure=exp, gain=g)
        self.cam.v4l2_set(brightness=br, contrast=ct, saturation=64, backlight_compensation=self.sp_blc.value())
        self.status.setText(f"Manual: exposure={exp} gain={g} brightness={br} contrast={ct} (0.1ms units)")

    def _set_auto(self) -> None:
        if self.cam is None:
            return
        self.cam.set_auto()
        self._sync_controls(exposure=157, gain=1, brightness=0, contrast=0)
        self.sp_exp.setEnabled(True); self.sp_gain.setEnabled(True)
        self.last_test = None
        self.status.setText("Camera reset to automatic exposure with neutral brightness/contrast.")

    def capture_light_burst(self) -> None:
        """Briefly use the screen as a colour/dot light stage and capture a burst.

        Runs only in this visible Light Lab window (never over the lock screen).
        The captured neutral frame is scored through the real daemon pipeline so
        colour normalisation / live mesh support can be tested in dim/coloured light.
        """
        if self.cam is None or self.engine is None:
            self.status.setText("Camera not ready for the 3D light burst.")
            return
        from .lightstage import LightStageOverlay, PATTERNS
        self.timer.stop()
        overlay = LightStageOverlay(self)
        captured: dict[str, list] = {}
        try:
            probe = self.cam.read()
            st = FaceEngine.luma_stats(probe) if probe is not None else {"mean": 120.0}
            if st.get("mean", 120.0) < 65.0:
                exp, gain = 220, 6
            elif st.get("mean", 120.0) > 205.0:
                exp, gain = 45, 1
            else:
                exp, gain = 90, 2
            self.cam.set_manual(exposure=exp, gain=gain)
            self.cam.v4l2_set(brightness=0, contrast=0, saturation=64, backlight_compensation=0)
            overlay.start()
            overlay.set_pattern("white", process=True)
            QApplication.processEvents()
            time.sleep(0.06)
            self.cam.grab(2)
            for name, _rgb, _dot in PATTERNS:
                overlay.set_pattern(name, process=True)
                QApplication.processEvents()
                time.sleep(0.07)
                got = self.cam.grab(2)
                if got:
                    captured[name] = got
        except Exception as exc:
            self.status.setText(f"3D light burst failed: {exc}")
        finally:
            try:
                overlay.stop()
            except Exception:
                pass
            try:
                self.cam.set_auto()
            except Exception:
                pass
            self._sync_controls(exposure=157, gain=1, brightness=0, contrast=0)
            self.sp_exp.setEnabled(True); self.sp_gain.setEnabled(True)
        # Choose a usable frame: prefer neutral white, then dots, then any colour.
        best_frame = None
        best_score = -1.0
        for name in ("white", "dots", "warm", "green", "red", "blue"):
            for fr in captured.get(name, [])[:2]:
                try:
                    work, dets, _m = self.engine.detect_best(fr, thorough=False)
                    if not dets:
                        continue
                    from .vision import select_primary_face
                    det = select_primary_face(dets, work.shape[1], work.shape[0])
                    if det is None:
                        continue
                    q = self.engine.face_quality(work, det)
                    luma = float(q.get("luma", 0.0))
                    # Prefer well-exposed face frames; penalise clipped/dark extremes.
                    score = float(det.score) * (1.0 if 40 <= luma <= 235 else 0.25)
                    if name == "white":
                        score *= 1.15
                    if score > best_score:
                        best_score, best_frame = score, fr
                except Exception:
                    continue
        self.timer.start(70)
        if best_frame is None:
            self.lbl_burst.setText(
                f"3D light burst captured {sum(len(v) for v in captured.values())} frames across "
                f"{len(captured)} screen patterns, but no usable face was found. Centre your face and retry."
            )
            self.status.setText(self.lbl_burst.text())
            return
        try:
            work, dets, _m = self.engine.detect_best(best_frame, thorough=True)
            from .vision import select_primary_face
            det = select_primary_face(dets, work.shape[1], work.shape[0]) if dets else None
            mesh = self.engine.face_mesh(work, det) if det is not None else None
            mesh_txt = f"{mesh[0].shape[0]} mesh points (score {mesh[2]:.2f})" if mesh is not None else "mesh unavailable"
        except Exception:
            mesh_txt = "mesh unavailable"
        self.lbl_burst.setText(
            f"3D light burst: {len(captured)} screen patterns / "
            f"{sum(len(v) for v in captured.values())} frames captured; live {mesh_txt}; "
            f"testing recognition on the best neutral-colour frame…"
        )
        self.status.setText(self.lbl_burst.text())
        self.last_test = None
        self.test_recognition(best_frame)

    # ---------------- auto tuning ----------------
    def _send_profile(self, rec: dict) -> dict:
        try:
            return request({"cmd": "save_light_profile", "profile": rec}, timeout=3)
        except Exception as exc:
            return {"ok": False, "status": "error", "message": str(exc)}

    def auto_tune(self, start_sun: bool = False) -> None:
        if self.cam is None or self.engine is None:
            return
        buttons = [b for b in (getattr(self, "btn_fix", None), getattr(self, "btn_reset", None)) if b is not None]
        for b in buttons:
            b.setEnabled(False)
        self.status.setText("Fixing light for your face…")
        QApplication.processEvents()
        self.last_test = None
        best = None
        best_has_face = False
        try:
            # Start from a clean automatic exposure (never inherit old manual settings).
            self.cam.set_auto()
            self._sync_controls(exposure=157, gain=1, brightness=0, contrast=0)
            QApplication.processEvents(); time.sleep(0.25)
            self.cam.grab(3)
            lo, hi = self.sp_lo.value(), self.sp_hi.value()
            # Quick look at the scene so backlit/dark scenes are exposed for the face.
            fr0, st0, det0, fl0, info0 = self._sample()
            raw_st0 = info0.get("raw_stats") or st0
            backlit0 = is_backlit_raw(raw_st0, info0.get("raw_face_luma"))
            if backlit0:
                exp, gain, br, ct = 90, 2, 0, 0
            elif raw_st0.get("mean", 255.0) < 65.0 or raw_st0.get("p95", 255.0) < 80.0:
                exp, gain, br, ct = 220, 6, 0, 0
            else:
                exp, gain, br, ct = 157, 2, 0, 0
            history = []
            for step in range(1, 13):
                self._apply_manual(exposure=exp, gain=gain, brightness=br, contrast=ct)
                for _ in range(3):
                    QApplication.processEvents(); time.sleep(0.06)
                self.cam.grab(2)
                raw_stats_list, raw_face_list, edit_face_list, infos = [], [], [], []
                last_frame = None
                for _ in range(3):
                    fr, st_i, det_i, fl_i, info_i = self._sample()
                    if fr is not None:
                        last_frame = fr
                        infos.append(info_i)
                        raw_stats_list.append(info_i.get("raw_stats") or st_i)
                        if info_i.get("raw_face_luma") is not None:
                            raw_face_list.append(float(info_i["raw_face_luma"]))
                        if fl_i is not None:
                            edit_face_list.append(float(fl_i))
                if not raw_stats_list:
                    break
                raw_st = dict(raw_stats_list[-1])
                raw_face = float(np.median(raw_face_list)) if raw_face_list else None
                edit_face = float(np.median(edit_face_list)) if edit_face_list else None
                has_face = bool(raw_face_list or edit_face_list) or any(
                    i.get("det_raw") is not None for i in infos)
                use_roi = self.preview.roi is not None and last_frame is not None
                roi_luma = None
                st_step = dict(raw_st)
                if use_roi:
                    x1, y1, x2, y2 = self.preview.roi
                    rframe = infos[-1].get("raw_frame") if infos else None
                    crop = rframe[y1:y2, x1:x2] if rframe is not None else None
                    if crop is not None and crop.size:
                        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                        roi_luma = float(gray.mean())
                        st_step["center"] = roi_luma
                        st_step["p95"] = float(np.percentile(gray, 95))
                        st_step["clipped"] = float((gray >= 250).mean())
                backlit = is_backlit_raw(raw_st, raw_face, roi_luma)
                cls = "backlit" if backlit else classify_light(st_step)
                self.last_fill = (infos[-1].get("fill") if infos else {}) or {}
                self.last_raw_stats = raw_st
                self.last_raw_face = raw_face
                rec = self._make_record(f"auto-step-{step}", st_step, edit_face,
                                        exp, gain, br, ct, cls)
                rec["raw_face_luma"] = None if raw_face is None else round(raw_face, 1)
                self._append_record(rec, send=False)
                history.append(rec)
                # Meter the RAW capture (before auto-fix) so we capture real photons.
                if use_roi and roi_luma is not None:
                    meter = roi_luma
                elif raw_face is not None:
                    meter = raw_face
                else:
                    meter = float(raw_st.get("center", 0.0))
                too_bright = (not backlit and
                              (st_step.get("clipped", 0.0) > 0.03 or
                               (not use_roi and raw_st.get("mean", 0.0) > 200.0)))
                if meter > hi or too_bright:
                    if exp > 9:
                        exp = max(9, int(exp * 0.55))
                    elif br > -64:
                        br = max(-64, br - 24)
                    elif gain > 1:
                        gain -= 1
                    elif ct > 0:
                        ct = 0
                    else:
                        break
                elif meter < lo:
                    if exp < 625:
                        exp = min(625, max(exp + 8, int(exp * 1.7)))
                    elif gain < 8:
                        gain += 1
                    elif br < 64:
                        br = min(64, br + 16)
                    else:
                        break
                else:
                    self._apply_manual(exposure=exp, gain=gain, brightness=br, contrast=ct)
                    if has_face:
                        best = rec
                        best_has_face = has_face
                        send_rec = dict(rec)
                        if send_rec["label"].startswith("auto-step"):
                            send_rec["label"] = "auto-fixed"
                        presp = self._send_profile(send_rec)
                        tag = "backlit" if backlit else cls
                        self.status.setText(f"Light fixed at step {step} ({tag}): exposure={exp} gain={gain} "
                                            f"brightness={br} contrast={ct}. "
                                            + ("Profile saved." if presp.get("ok") else
                                               f"Profile NOT saved: {presp.get('message', 'rejected')}"))
                    else:
                        self.status.setText("Face not detected yet — centre your face, move closer, or drag a box around your face on the preview and press Fix Light Now again.")
                    break
            if best is None and history:
                last = history[-1]
                self._apply_manual(exposure=last["exposure"], gain=last["gain"],
                                   brightness=last["brightness"], contrast=last["contrast"])
                if last.get("face_luma") is not None:
                    best = last
                    best_has_face = True
                    send_rec = dict(last)
                    if send_rec["label"].startswith("auto-step"):
                        send_rec["label"] = "auto-fixed"
                    presp = self._send_profile(send_rec)
                    self.status.setText("Light fixed at sensor limits — settings applied. "
                                        + ("Profile saved." if presp.get("ok") else
                                           f"Profile NOT saved: {presp.get('message', 'rejected')}"))
                else:
                    self.status.setText("Face not detected — centre your face, move closer, or drag a box around your face on the preview and press Fix Light Now again.")
        finally:
            for b in buttons:
                b.setEnabled(True)
            self.sp_exp.setEnabled(False); self.sp_gain.setEnabled(False)
        # Immediately score the tuned settings against the enrolled face.
        self.test_recognition()

    # ---------------- records ----------------
    def test_recognition(self, frame=None) -> None:
        """Score the current camera frame with the real enrolled-face pipeline."""
        frame = self.frame if frame is None else frame
        if frame is None:
            self.lbl_rec.setText("recognition: no camera frame yet.")
            return
        try:
            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            if not ok:
                self.lbl_rec.setText("recognition: could not encode frame.")
                return
            res = request({"cmd": "test_frame", "user": self.user,
                           "image_b64": base64.b64encode(buf.tobytes()).decode()}, timeout=6)
        except Exception as exc:
            self.lbl_rec.setText(f"recognition: daemon unavailable ({exc})")
            self.last_test = None
            return
        self.last_test = res
        self.last_test_ts = time.time()
        if res.get("ok") and res.get("face_found"):
            good = bool(res.get("verified"))
            col = GREEN if good else RED
            verdict = "MATCH ✓" if good else "NO MATCH ✗"
            fill = res.get("fill") or {}
            ftxt = ""
            if fill.get("applied"):
                ftxt = f" (auto fill ×{fill.get('gain', 1)}, bg −{int(round(fill.get('background_tamed', 0) * 100))}%)"
            mesh_txt = ""
            if res.get("mesh_enrolled"):
                mesh_txt = (f"  ·  3D mesh {res.get('mesh_dist')} (max {res.get('mesh_max')})"
                            if res.get("mesh_dist") is not None else "  ·  3D mesh: extraction unavailable")
                if res.get("texture_similarity") is not None:
                    mesh_txt += f", texture {res.get('texture_similarity')}"
            self.lbl_rec.setText(
                f"recognition: {verdict}  ·  score {res.get('score')} (need ≥{res.get('threshold')})  ·  "
                f"liveness {res.get('liveness_real')} (need ≥{res.get('liveness_threshold')})  ·  "
                f"geometry {res.get('geometry_dist')} (max {res.get('geometry_max')}){mesh_txt}  ·  "
                f"view {res.get('best_view', 'raw')} / cast {res.get('color_cast')}  ·  "
                f"face luma {res.get('face_luma')} (before fill {res.get('raw_face_luma')}){ftxt}"
                + ("" if good else f"  — {res.get('message')}")
            )
            self.lbl_rec.setStyleSheet(f"background:{CARD2}; border:1px solid {col}; border-radius:8px; padding:7px 10px; color:{col}; font-weight:700;")
        else:
            msg = res.get("message") or "No usable face detected"
            self.lbl_rec.setText(f"recognition: NO FACE — {msg}  Centre your face, move to arm's length, or drag a box around your face and try again.")
            self.lbl_rec.setStyleSheet(f"background:{CARD2}; border:1px solid {AMBER}; border-radius:8px; padding:7px 10px; color:{AMBER}; font-weight:700;")

    def _make_record(self, label: str, st: dict | None = None, face_luma: float | None = None,
                     exp: int | None = None, gain: int | None = None, br: int | None = None,
                     ct: int | None = None, cls: str | None = None) -> dict:
        st = st or self.stats or {}
        cls_stats = dict(st)
        roi = self.preview.roi
        if roi:
            cls_stats["mean"] = st.get("center", st.get("mean", 0))
        rec = {
            "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
            "epoch": time.time(),
            "user": self.user,
            "label": (self.ed_label.text().strip() or label),
            "light_class": cls or classify_light(cls_stats),
            "metering_area": list(roi) if roi else "full_frame",
            "mean": round(float(st.get("mean", 0)), 1),
            "center": round(float(st.get("center", 0)), 1),
            "p95": round(float(st.get("p95", 0)), 1),
            "clipped": round(float(st.get("clipped", 0)), 4),
            "face_luma": None if face_luma is None else round(float(face_luma), 1),
            "face_size": self.face_size,
            "exposure": int(self.sp_exp.value() if exp is None else exp),
            "gain": int(self.sp_gain.value() if gain is None else gain),
            "brightness": int(self.sp_bright.value() if br is None else br),
            "contrast": int(self.sp_contrast.value() if ct is None else ct),
            "local_edits": sanitize_edits(self.preview.points),
            "auto_fill": dict(getattr(self, "last_fill", {}) or {}),
            "raw_face_luma": (None if getattr(self, "last_raw_face", None) is None
                              else round(float(self.last_raw_face), 1)),
        }
        if self.last_test is not None and (time.time() - self.last_test_ts) < 8.0:
            t = self.last_test
            rec["recognition"] = {
                "face_found": bool(t.get("face_found")),
                "verified": bool(t.get("verified")) if t.get("face_found") else False,
                "score": t.get("score"), "threshold": t.get("threshold"),
                "liveness_real": t.get("liveness_real"), "liveness_threshold": t.get("liveness_threshold"),
                "geometry_dist": t.get("geometry_dist"), "geometry_max": t.get("geometry_max"),
                "message": t.get("message"),
            }
        return rec

    def _append_record(self, rec: dict, send: bool = True) -> dict | None:
        self.snapshots.append(rec)
        try:
            LOCAL_LOG_DIR.mkdir(parents=True, exist_ok=True)
            with open(LOCAL_LOG, "a") as f:
                f.write(json.dumps(rec, separators=(",", ":")) + "\n")
        except Exception:
            pass
        resp = self._send_profile(rec) if send else None
        row = self.table.rowCount()
        self.table.insertRow(row)
        rc = rec.get("recognition")
        if not rc:
            rec_txt = "—"
        elif not rc.get("face_found"):
            rec_txt = "no face"
        elif rc.get("verified"):
            rec_txt = f"✓ {rc.get('score')}"
        else:
            rec_txt = f"✗ {rc.get('score')}"
        vals = [rec["timestamp"][11:19], rec["label"][:18], rec["light_class"],
                "—" if rec["face_luma"] is None else f"{rec['face_luma']:.0f}",
                f"{rec['clipped']*100:.1f}", rec_txt]
        for c, v in enumerate(vals):
            self.table.setItem(row, c, QTableWidgetItem(v))
        self.table.scrollToBottom()
        return resp

    def save_snapshot(self, label: str) -> None:
        if self.last_test is None or (time.time() - self.last_test_ts) > 8.0:
            self.test_recognition()
        # Pass real metering values: previously face_luma defaulted to None here,
        # so the engine rejected every saved profile even though the JPEG saved.
        rec = self._make_record(label, self.stats, self.face_luma)
        snap_path = None
        if self.frame is not None:
            try:
                snap_dir = LOCAL_LOG_DIR / "snapshots"
                snap_dir.mkdir(parents=True, exist_ok=True)
                safe_label = "".join(c if c.isalnum() or c in "-_" else "_" for c in rec["label"])[:32]
                snap_path = snap_dir / f"{time.strftime('%Y%m%d-%H%M%S')}_{safe_label}.jpg"
                if not cv2.imwrite(str(snap_path), self.frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92]):
                    snap_path = None
            except Exception:
                snap_path = None
        rec["snapshot_path"] = str(snap_path) if snap_path else None
        presp = self._append_record(rec, send=True)
        rc = rec.get("recognition")
        if rc and rc.get("face_found"):
            rtxt = f"recognition {'MATCH' if rc.get('verified') else 'NO MATCH'} ({rc.get('score')})"
        elif rc:
            rtxt = "recognition: NO FACE DETECTED"
        else:
            rtxt = "recognition: untested"
        img_txt = f" Snapshot image: {snap_path}" if snap_path else " (no snapshot image)"
        if presp is not None and presp.get("ok"):
            prof_txt = f"Light profile saved to engine (total {presp.get('saved', '?')})."
        else:
            prof_txt = "Light profile NOT saved to engine: " + str((presp or {}).get("message", "daemon unavailable"))
        self.status.setText(f"Saved '{rec['label']}' at {rec['timestamp']} — light={rec['light_class']}, "
                            f"face_luma={rec.get('face_luma')}, exposure={rec['exposure']}, gain={rec['gain']}, "
                            f"{rtxt}.{img_txt} {prof_txt}")

    def _export(self) -> None:
        path = LOCAL_LOG_DIR / f"light_lab_export_{int(time.time())}.jsonl"
        try:
            LOCAL_LOG_DIR.mkdir(parents=True, exist_ok=True)
            with open(path, "w") as f:
                for r in self.snapshots:
                    f.write(json.dumps(r) + "\n")
            self.status.setText(f"Exported {len(self.snapshots)} saved scenarios to {path}")
        except Exception as exc:
            self.status.setText(f"Export failed: {exc}")

    def closeEvent(self, event) -> None:
        self.timer.stop()
        if self.cam is not None:
            try:
                self.cam.set_auto()
            except Exception:
                pass
            try:
                self.cam.close()
            except Exception:
                pass
        super().closeEvent(event)


def main(argv: list[str] | None = None) -> int:
    app = QApplication([sys.argv[0]])
    app.setApplicationName(f"{APP_NAME} Light Lab")
    win = LightLab()
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
