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
    if st.get("mean", 255.0) < 65.0 or st.get("p95", 255.0) < 72.0:
        return "dark"
    if (st.get("center", 255.0) < 90.0 and
            (st.get("clipped", 0.0) > 0.015 or st.get("p95", 0.0) >= 248.0 or
             (st.get("mean", 0.0) - st.get("center", 0.0)) > 40.0)):
        return "backlit"
    if st.get("clipped", 0.0) > 0.02 or st.get("mean", 0.0) > 215.0 or st.get("p95", 0.0) >= 252.0:
        return "glare"
    return "normal"


def is_backlit_raw(raw_st: dict, raw_face: float | None = None, roi_luma: float | None = None) -> bool:
    """True when the subject/face is dark because the background is much brighter."""
    if classify_light(raw_st) == "backlit":
        return True
    backdrop = (raw_st.get("clipped", 0.0) > 0.015 or raw_st.get("p95", 0.0) >= 248.0 or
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
        hdr = QLabel("Light Lab — sunlight / glare engineering"); hdr.setObjectName("big")
        left.addWidget(hdr)
        sub = QLabel("Measure the light, tune exposure live, auto-reduce in harsh sunlight, and save timestamped scenarios. "
                     "Saved glare profiles are stored in the engine's light-profile store automatically.")
        sub.setObjectName("muted"); sub.setWordWrap(True); left.addWidget(sub)
        self.preview = CameraView("Starting camera…")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(640, 440)
        self.preview.setStyleSheet(f"background: #050914; border: 1px solid {BORDER}; border-radius: 12px;")
        self.preview.setCursor(Qt.CursorShape.CrossCursor)
        self.preview.on_roi = self._on_roi_changed
        self.preview.on_points_change = self._on_points_changed
        left.addWidget(self.preview, 1)
        area_row = QHBoxLayout(); area_row.setSpacing(8)
        area_row.addWidget(QLabel("Preview drag:"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("Light point (add / move)", "point")
        self.mode_combo.addItem("Metering area (box)", "roi")
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        area_row.addWidget(self.mode_combo)
        self.lbl_roi = QLabel("Click preview to add a light point; drag points to move them. Use brightness (−) to reduce glare spots and (+) to lift shadow spots.")
        self.lbl_roi.setObjectName("muted"); self.lbl_roi.setWordWrap(True)
        btn_full = QPushButton("Use full frame")
        btn_full.clicked.connect(self._clear_roi)
        area_row.addWidget(self.lbl_roi, 1); area_row.addWidget(btn_full)
        left.addLayout(area_row)
        meter = QHBoxLayout(); meter.setSpacing(10)
        self.lbl_class = QLabel("light: —"); self.lbl_class.setObjectName("pill")
        self.lbl_face = QLabel("area/face luma: —"); self.lbl_face.setObjectName("pill")
        self.lbl_mean = QLabel("roi mean: —"); self.lbl_mean.setObjectName("pill")
        self.lbl_clip = QLabel("clipped: —"); self.lbl_clip.setObjectName("pill")
        self.lbl_p95 = QLabel("p95: —"); self.lbl_p95.setObjectName("pill")
        for w in (self.lbl_class, self.lbl_face, self.lbl_mean, self.lbl_clip, self.lbl_p95):
            meter.addWidget(w)
        meter.addStretch(1)
        left.addLayout(meter)
        self.lbl_rec = QLabel("recognition: not tested — tune the light, then click “Test Recognition Now”.")
        self.lbl_rec.setWordWrap(True)
        self.lbl_rec.setStyleSheet(f"background:{CARD2}; border:1px solid {BORDER}; border-radius:8px; padding:7px 10px; color:{MUTED}; font-weight:600;")
        left.addWidget(self.lbl_rec)
        self.status = QLabel("Manual mode: Auto (camera controls).")
        self.status.setObjectName("muted"); self.status.setWordWrap(True)
        left.addWidget(self.status)

        right_wrap = QWidget(); right_wrap.setFixedWidth(470)
        scroll = QScrollArea(); scroll.setWidgetResizable(True); scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidget(right_wrap)
        right = QVBoxLayout(right_wrap); right.setContentsMargins(0, 0, 6, 0); right.setSpacing(8)

        # manual controls
        ctl = QGroupBox("Manual camera controls (live sliders)"); g = QGridLayout(ctl); g.setSpacing(8)
        self.sp_exp = QSpinBox(); self.sp_exp.setRange(9, 625); self.sp_exp.setValue(157)
        self.sp_gain = QSpinBox(); self.sp_gain.setRange(1, 8); self.sp_gain.setValue(1)
        self.sp_bright = QSpinBox(); self.sp_bright.setRange(-64, 64); self.sp_bright.setValue(0)
        self.sp_contrast = QSpinBox(); self.sp_contrast.setRange(0, 95); self.sp_contrast.setValue(0)
        self.sp_blc = QSpinBox(); self.sp_blc.setRange(0, 3); self.sp_blc.setValue(0)
        self.sliders: dict[str, QSlider] = {}
        rows = (("Exposure (0.1 ms)", self.sp_exp), ("Gain", self.sp_gain),
                ("Brightness", self.sp_bright), ("Contrast", self.sp_contrast),
                ("Backlight comp", self.sp_blc))
        for i, (name, spin) in enumerate(rows):
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(spin.minimum(), spin.maximum())
            slider.setValue(spin.value())
            slider.setMinimumWidth(170)
            spin.setFixedWidth(72)
            self.sliders[name] = slider
            g.addWidget(QLabel(name), i, 0)
            g.addWidget(spin, i, 1)
            g.addWidget(slider, i, 2)
            self._link_spin_slider(spin, slider)
        g.setColumnStretch(2, 1)
        brow = QHBoxLayout()
        self.btn_auto = QPushButton("Auto (camera)"); self.btn_apply = QPushButton("Apply Manual")
        self.btn_apply.setObjectName("primary")
        brow.addWidget(self.btn_auto); brow.addWidget(self.btn_apply)
        g.addLayout(brow, 5, 0, 1, 3)
        self.btn_auto.clicked.connect(self._set_auto)
        self.btn_apply.clicked.connect(self._apply_manual)
        hint = QLabel("Drag any slider to change exposure/brightness live — it switches the camera to manual automatically.")
        hint.setObjectName("muted"); hint.setWordWrap(True)
        g.addWidget(hint, 6, 0, 1, 3)
        right.addWidget(ctl)

        # ---- automatic virtual fill / backlit rescue -------------------
        fillg = QGroupBox("Virtual fill light — backlit / reflection rescue"); fv = QVBoxLayout(fillg); fv.setSpacing(6)
        self.chk_auto_fill = QCheckBox("Auto-relight my face + reduce bright background (live)")
        self.chk_auto_fill.setChecked(True)
        self.chk_auto_fill.stateChanged.connect(self._on_auto_fill_toggled)
        fv.addWidget(self.chk_auto_fill)
        finfo = QLabel("Finds your face even in dark/backlit frames, rolls off bright window or reflection light around it, and lifts the face region like a virtual flashlight pointed at you. Applied live to preview, recognition, snapshots — and automatically by the lock-screen engine.")
        finfo.setObjectName("muted"); finfo.setWordWrap(True); fv.addWidget(finfo)
        right.addWidget(fillg)

        # ---- local light editor (many dodge/burn points) ---------------
        local = QGroupBox("Local light editor — point brighten / reduce"); lv = QVBoxLayout(local); lv.setSpacing(7)
        linfo = QLabel("Click the preview to drop light points. Positive strength brightens that area; negative reduces glare/reflection there. Drag a point to move it (up to 12 points). Applied live to preview and saved with the snapshot.")
        linfo.setObjectName("muted"); linfo.setWordWrap(True); lv.addWidget(linfo)
        self.point_list = QListWidget(); self.point_list.setMaximumHeight(96)
        self.point_list.currentRowChanged.connect(self._select_point_from_list)
        lv.addWidget(self.point_list)
        srow = QHBoxLayout(); srow.addWidget(QLabel("Strength"))
        self.sl_pt_strength = QSlider(Qt.Orientation.Horizontal)
        self.sl_pt_strength.setRange(-100, 100); self.sl_pt_strength.setValue(35); self.sl_pt_strength.setMinimumWidth(150)
        self.lbl_pt_strength = QLabel("+35"); self.lbl_pt_strength.setFixedWidth(48)
        srow.addWidget(self.sl_pt_strength, 1); srow.addWidget(self.lbl_pt_strength); lv.addLayout(srow)
        rrow = QHBoxLayout(); rrow.addWidget(QLabel("Radius"))
        self.sl_pt_radius = QSlider(Qt.Orientation.Horizontal)
        self.sl_pt_radius.setRange(5, 60); self.sl_pt_radius.setValue(22); self.sl_pt_radius.setMinimumWidth(150)
        self.lbl_pt_radius = QLabel("22%"); self.lbl_pt_radius.setFixedWidth(48)
        rrow.addWidget(self.sl_pt_radius, 1); rrow.addWidget(self.lbl_pt_radius); lv.addLayout(rrow)
        self.sl_pt_strength.valueChanged.connect(self._on_point_slider)
        self.sl_pt_radius.valueChanged.connect(self._on_point_slider)
        prow = QHBoxLayout()
        b_del = QPushButton("Remove selected point"); b_clear = QPushButton("Clear all points")
        b_del.clicked.connect(self._remove_selected_point); b_clear.clicked.connect(self._clear_points)
        prow.addWidget(b_del); prow.addWidget(b_clear); lv.addLayout(prow)
        right.addWidget(local)

        # auto tune
        tune = QGroupBox("Automatic light reduction / tuning"); t = QVBoxLayout(tune); t.setSpacing(8)
        tgt = QHBoxLayout()
        tgt.addWidget(QLabel("Target face luma min")); self.sp_lo = QSpinBox(); self.sp_lo.setRange(30, 160); self.sp_lo.setValue(85)
        tgt.addWidget(self.sp_lo); tgt.addWidget(QLabel("max")); self.sp_hi = QSpinBox(); self.sp_hi.setRange(100, 225); self.sp_hi.setValue(180)
        tgt.addWidget(self.sp_hi); t.addLayout(tgt)
        trow = QHBoxLayout()
        self.btn_tune = QPushButton("Auto-Tune for Light"); self.btn_tune.setObjectName("primary")
        self.btn_sun = QPushButton("Sunlight Reduce")
        trow.addWidget(self.btn_tune); trow.addWidget(self.btn_sun); t.addLayout(trow)
        self.btn_tune.clicked.connect(lambda: self.auto_tune(start_sun=False))
        self.btn_sun.clicked.connect(lambda: self.auto_tune(start_sun=True))
        tune_hint = QLabel("Tries exposures/gain/brightness step by step, records every measurement with a timestamp, "
                           "stops when the face is in the target range with <3% clipped pixels, and saves the profile to the engine.")
        tune_hint.setObjectName("muted"); tune_hint.setWordWrap(True); t.addWidget(tune_hint)
        right.addWidget(tune)

        # save / notes
        snap = QGroupBox("Saved scenarios (timestamped)"); srow = QVBoxLayout(snap); srow.setSpacing(8)
        nrow = QHBoxLayout()
        nrow.addWidget(QLabel("Scenario label")); self.ed_label = QLineEdit(); self.ed_label.setPlaceholderText("e.g. sunlight window 2pm")
        nrow.addWidget(self.ed_label, 1); srow.addLayout(nrow)
        sbtns = QHBoxLayout()
        b_test = QPushButton("Test Recognition Now")
        b_test.clicked.connect(self.test_recognition)
        b_save = QPushButton("Capture & Save Snapshot"); b_save.setObjectName("primary")
        b_save.clicked.connect(lambda: self.save_snapshot("manual"))
        b_exp = QPushButton("Export JSONL")
        b_exp.clicked.connect(self._export)
        sbtns.addWidget(b_test); sbtns.addWidget(b_save); sbtns.addWidget(b_exp); srow.addLayout(sbtns)
        self.table = QTableWidget(0, 10)
        self.table.setHorizontalHeaderLabels(["Time", "Label", "Light", "Face", "Mean", "Clip%", "Exp", "Gain", "Br", "Rec"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.verticalHeader().setVisible(False)
        self.table.setMinimumHeight(180)
        srow.addWidget(self.table)
        self.lbl_saved = QLabel(f"Local log: {LOCAL_LOG}")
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
        self.status.setText("Auto virtual fill ON — bright background is tamed and the face is lifted live." if on
                            else "Auto virtual fill OFF — showing camera + manual local edits only.")

    def _sample(self) -> tuple[np.ndarray | None, dict, object, float | None, dict]:
        if self.cam is None:
            return None, {}, None, None, {}
        raw = self.cam.read()
        if raw is None:
            return None, {}, None, None, {}
        raw_st = FaceEngine.luma_stats(raw)
        det_raw = None
        lifted = False
        face_luma_raw = None
        try:
            if self.engine is not None:
                dets = self.engine.detect(raw)
                if not dets:
                    dets = self.engine.detect(gamma_lift(raw))
                    lifted = bool(dets)
                det_raw = select_primary_face(dets, raw.shape[1], raw.shape[0]) if dets else None
                if det_raw is not None:
                    q0 = self.engine.face_quality(raw, det_raw)
                    face_luma_raw = float(q0.get("luma", 0.0))
        except Exception:
            det_raw = None
        frame = raw
        fill_info: dict = {}
        auto_on = hasattr(self, "chk_auto_fill") and self.chk_auto_fill.isChecked()
        if auto_on:
            try:
                if det_raw is not None:
                    frame, fill_info = relight_face(
                        raw, (det_raw.x, det_raw.y, det_raw.w, det_raw.h),
                        target_luma=105.0, max_gain=3.4)
                elif is_backlit_raw(raw_st, None):
                    frame, fill_info = relight_face(raw, None, target_luma=105.0, max_gain=3.4)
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
                dets2 = self.engine.detect(frame)
                det2 = select_primary_face(dets2, frame.shape[1], frame.shape[0]) if dets2 else None
                if det2 is not None:
                    det = det2
                if det is not None:
                    q = self.engine.face_quality(frame, det)
                    fl = float(q.get("luma", 0.0))
        except Exception:
            pass
        info = {"raw_frame": raw, "raw_stats": raw_st, "raw_face_luma": face_luma_raw,
                "det_raw": det_raw, "face_lifted": lifted, "fill": fill_info}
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
                self.sliders["Exposure (0.1 ms)"].setValue(self.sp_exp.value())
            if gain is not None:
                self.sp_gain.setValue(max(1, min(8, int(gain))))
                self.sliders["Gain"].setValue(self.sp_gain.value())
            if brightness is not None:
                self.sp_bright.setValue(max(-64, min(64, int(brightness))))
                self.sliders["Brightness"].setValue(self.sp_bright.value())
            if contrast is not None:
                self.sp_contrast.setValue(max(0, min(95, int(contrast))))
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
            self.lbl_roi.setText(f"Metering area: selected {x2-x1}×{y2-y1} px at ({x1},{y1}) — light readouts & Auto-Tune now use only this box.")
        self.status.setText("Metering area updated.")

    def _clear_roi(self) -> None:
        self.preview.roi = None
        self.lbl_roi.setText("Metering area: full frame — drag a box on the preview to meter just that spot.")
        self.status.setText("Metering area reset to full frame.")

    # ---------------- local light points (dodge & burn) ----------------
    def _on_mode_changed(self, *_):
        self.preview.mode = self.mode_combo.currentData() or "point"
        if self.preview.mode == "point":
            self.status.setText("Preview mode: click to add light points, drag points to move them.")
        else:
            self.status.setText("Preview mode: drag a box to select the metering area.")

    def _refresh_point_list(self) -> None:
        self._pt_sync = True
        try:
            self.point_list.blockSignals(True)
            self.point_list.clear()
            for i, p in enumerate(self.preview.points):
                s = int(round(p.get("strength", 0)))
                r = int(round(p.get("radius", 0.2) * 100))
                self.point_list.addItem(f"#{i+1}  {'+' if s >= 0 else ''}{s}  @ ({p['x']:.2f}, {p['y']:.2f})  r={r}%")
            if 0 <= self.preview.selected < len(self.preview.points):
                self.point_list.setCurrentRow(self.preview.selected)
                p = self.preview.points[self.preview.selected]
                s = int(round(p.get("strength", 0))); r = int(round(p.get("radius", 0.2) * 100))
                self.sl_pt_strength.blockSignals(True); self.sl_pt_strength.setValue(s); self.sl_pt_strength.blockSignals(False)
                self.sl_pt_radius.blockSignals(True); self.sl_pt_radius.setValue(max(5, min(60, r))); self.sl_pt_radius.blockSignals(False)
                self.lbl_pt_strength.setText(f"{'+' if s >= 0 else ''}{s}")
                self.lbl_pt_radius.setText(f"{r}%")
            self.point_list.blockSignals(False)
        finally:
            self._pt_sync = False

    def _on_points_changed(self) -> None:
        self._refresh_point_list()
        self.last_test = None
        n = len(self.preview.points)
        self.status.setText(f"Local light editor: {n} point(s). Live preview shows the edited light; Test Recognition scores this edited frame.")

    def _select_point_from_list(self, row: int) -> None:
        if getattr(self, "_pt_sync", False):
            return
        if 0 <= row < len(self.preview.points):
            self.preview.selected = row
            self._refresh_point_list()

    def _on_point_slider(self, *_):
        if getattr(self, "_pt_sync", False):
            return
        row = self.preview.selected
        if not (0 <= row < len(self.preview.points)):
            return
        p = self.preview.points[row]
        p["strength"] = float(self.sl_pt_strength.value())
        p["radius"] = float(self.sl_pt_radius.value()) / 100.0
        self.lbl_pt_strength.setText(f"{'+' if p['strength'] >= 0 else ''}{int(p['strength'])}")
        self.lbl_pt_radius.setText(f"{self.sl_pt_radius.value()}%")
        self._refresh_point_list()
        self.last_test = None

    def _remove_selected_point(self) -> None:
        row = self.preview.selected
        if 0 <= row < len(self.preview.points):
            self.preview.points.pop(row)
            self.preview.selected = min(row, len(self.preview.points) - 1)
            self._on_points_changed()

    def _clear_points(self) -> None:
        self.preview.points.clear()
        self.preview.selected = -1
        self._on_points_changed()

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
        self.lbl_mean.setText(f"{'area' if roi else 'mean'}: {st['center'] if roi else st['mean']:.0f}")
        self.lbl_clip.setText(f"clipped: {st['clipped']*100:.1f}%")
        self.lbl_p95.setText(f"p95: {st['p95']:.0f}")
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
            cv2.putText(vis, "metering area", (x1 + 4, min(vis.shape[0] - 6, y2 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (34, 211, 238), 1)
        # local light points: green = brighten (+), red = reduce (-)
        vh, vw = vis.shape[:2]
        for idx, p in enumerate(self.preview.points):
            cx = int(p["x"] * vw); cy = int(p["y"] * vh)
            rr = max(8, int(p.get("radius", 0.2) * min(vh, vw)))
            s = int(round(p.get("strength", 0)))
            col = (80, 230, 130) if s >= 0 else (80, 80, 250)
            thick = 3 if idx == self.preview.selected else 2
            cv2.circle(vis, (cx, cy), rr, col, thick)
            cv2.circle(vis, (cx, cy), 3, col, -1)
            cv2.putText(vis, f"#{idx+1} {'+' if s >= 0 else ''}{s}", (cx + rr + 4, max(16, cy - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
        if fill.get("applied"):
            parts = [f"auto fill x{fill.get('gain', 1):.2f}"]
            if fill.get("background_tamed", 0):
                parts.append(f"bg light -{int(round(fill['background_tamed'] * 100))}%")
            if fill.get("fallback"):
                parts.append("centre fallback")
            cv2.putText(vis, " · ".join(parts), (12, max(20, vh - 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 230, 130), 2)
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
        self.sp_exp.setEnabled(True); self.sp_gain.setEnabled(True)
        self.status.setText("Camera auto-exposure enabled.")

    # ---------------- auto tuning ----------------
    def _send_profile(self, rec: dict) -> None:
        try:
            request({"cmd": "save_light_profile", "profile": rec}, timeout=3)
        except Exception:
            pass

    def auto_tune(self, start_sun: bool = False) -> None:
        if self.cam is None or self.engine is None:
            return
        for b in (self.btn_tune, self.btn_sun, self.btn_apply, self.btn_auto):
            b.setEnabled(False)
        self.status.setText("Auto-tuning…")
        QApplication.processEvents()
        self.last_test = None
        best = None
        try:
            lo, hi = self.sp_lo.value(), self.sp_hi.value()
            # Quick look at the scene so backlit scenes are not exposed down like glare.
            fr0, st0, det0, fl0, info0 = self._sample()
            raw_st0 = info0.get("raw_stats") or st0
            backlit0 = is_backlit_raw(raw_st0, info0.get("raw_face_luma"))
            if start_sun and not backlit0:
                exp, gain, br, ct = 9, 1, -32, 0
            elif start_sun or backlit0:
                exp, gain, br, ct = 90, 2, 0, 0
            else:
                exp = self.sp_exp.value() if self.sp_exp.isEnabled() else 157
                gain, br, ct = 1, 0, 0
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
                # Meter the RAW capture (before virtual fill) so we capture real photons.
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
                    best = rec
                    self._apply_manual(exposure=exp, gain=gain, brightness=br, contrast=ct)
                    self._send_profile(rec)
                    tag = "backlit rescue" if backlit else cls
                    self.status.setText(f"Auto-tune converged at step {step} ({tag}): exposure={exp} gain={gain} "
                                        f"brightness={br} contrast={ct} — best profile sent to engine.")
                    break
            if best is None and history:
                last = history[-1]
                best = last
                self._apply_manual(exposure=last["exposure"], gain=last["gain"],
                                   brightness=last["brightness"], contrast=last["contrast"])
                self._send_profile(last)
                self.status.setText("Auto-tune finished at sensor limits — last settings applied and sent as profile.")
        finally:
            for b in (self.btn_tune, self.btn_sun, self.btn_apply, self.btn_auto):
                b.setEnabled(True)
            self.sp_exp.setEnabled(False); self.sp_gain.setEnabled(False)
        # Immediately score the tuned settings against the enrolled face.
        self.test_recognition()

    # ---------------- records ----------------
    def test_recognition(self) -> None:
        """Score the current camera frame with the real enrolled-face pipeline."""
        if self.frame is None:
            self.lbl_rec.setText("recognition: no camera frame yet.")
            return
        try:
            ok, buf = cv2.imencode(".jpg", self.frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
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
            self.lbl_rec.setText(
                f"recognition: {verdict}  ·  score {res.get('score')} (need ≥{res.get('threshold')})  ·  "
                f"liveness {res.get('liveness_real')} (need ≥{res.get('liveness_threshold')})  ·  "
                f"geometry {res.get('geometry_dist')} (max {res.get('geometry_max')})  ·  "
                f"face luma {res.get('face_luma')} (before fill {res.get('raw_face_luma')}){ftxt}"
                + ("" if good else f"  — {res.get('message')}")
            )
            self.lbl_rec.setStyleSheet(f"background:{CARD2}; border:1px solid {col}; border-radius:8px; padding:7px 10px; color:{col}; font-weight:700;")
        else:
            msg = res.get("message") or "No usable face detected"
            self.lbl_rec.setText(f"recognition: NO FACE — {msg}  (lower exposure if washed out, raise it if too dark, centre & move to arm's length)")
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

    def _append_record(self, rec: dict, send: bool = True) -> None:
        self.snapshots.append(rec)
        try:
            LOCAL_LOG_DIR.mkdir(parents=True, exist_ok=True)
            with open(LOCAL_LOG, "a") as f:
                f.write(json.dumps(rec, separators=(",", ":")) + "\n")
        except Exception:
            pass
        if send:
            try:
                request({"cmd": "save_light_profile", "profile": rec}, timeout=3)
            except Exception:
                pass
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
                f"{rec['mean']:.0f}", f"{rec['clipped']*100:.1f}",
                str(rec["exposure"]), str(rec["gain"]), str(rec["brightness"]), rec_txt]
        for c, v in enumerate(vals):
            self.table.setItem(row, c, QTableWidgetItem(v))
        self.table.scrollToBottom()

    def save_snapshot(self, label: str) -> None:
        if self.last_test is None or (time.time() - self.last_test_ts) > 8.0:
            self.test_recognition()
        rec = self._make_record(label)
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
        self._append_record(rec, send=True)
        rc = rec.get("recognition")
        if rc and rc.get("face_found"):
            rtxt = f"recognition {'MATCH' if rc.get('verified') else 'NO MATCH'} ({rc.get('score')})"
        elif rc:
            rtxt = "recognition: NO FACE DETECTED"
        else:
            rtxt = "recognition: untested"
        img_txt = f" Snapshot image: {snap_path}" if snap_path else ""
        self.status.setText(f"Saved '{rec['label']}' at {rec['timestamp']} — light={rec['light_class']}, "
                            f"exposure={rec['exposure']}, gain={rec['gain']}, {rtxt}.{img_txt} Sent to engine light-profile store.")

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
