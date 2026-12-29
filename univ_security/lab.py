"""UNIV SECURITY — Light Lab: visual sunlight/exposure engineer & scenario recorder."""
from __future__ import annotations

import getpass
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PyQt6.QtCore import QTimer, Qt
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (QApplication, QComboBox, QDoubleSpinBox, QGridLayout, QGroupBox,
                             QHBoxLayout, QLabel, QLineEdit, QMainWindow, QPushButton,
                             QScrollArea, QSpinBox, QTableWidget, QTableWidgetItem,
                             QVBoxLayout, QWidget)

from . import APP_NAME, __version__
from .cli import request
from .config import MODELS_DIR
from .platforms import Camera, find_camera
from .vision import FaceEngine, select_primary_face

BG = "#070b18"; CARD = "#0e1629"; CARD2 = "#121d35"; BORDER = "#1e2d4d"
TEXT = "#e6f1ff"; MUTED = "#8aa2c7"; ACCENT = "#22d3ee"; GREEN = "#34d399"
RED = "#f87171"; AMBER = "#fbbf24"
LOCAL_LOG_DIR = Path.home() / ".local/share/univ-security"
LOCAL_LOG = LOCAL_LOG_DIR / "light_lab.jsonl"


def classify_light(st: dict) -> str:
    if st["center"] < 38.0 or st["p95"] < 70.0:
        return "dark"
    if st["clipped"] > 0.02 or st["mean"] > 215.0 or st["p95"] >= 252.0:
        return "glare"
    return "normal"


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
        self.stats: dict = {}
        self.face_luma = None
        self.face_size = 0
        self.det_count = 0
        self.snapshots: list[dict] = []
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
        self.preview = QLabel("Starting camera…")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(640, 440)
        self.preview.setStyleSheet(f"background: #050914; border: 1px solid {BORDER}; border-radius: 12px;")
        left.addWidget(self.preview, 1)
        meter = QHBoxLayout(); meter.setSpacing(10)
        self.lbl_class = QLabel("light: —"); self.lbl_class.setObjectName("pill")
        self.lbl_face = QLabel("face luma: —"); self.lbl_face.setObjectName("pill")
        self.lbl_mean = QLabel("mean: —"); self.lbl_mean.setObjectName("pill")
        self.lbl_clip = QLabel("clipped: —"); self.lbl_clip.setObjectName("pill")
        self.lbl_p95 = QLabel("p95: —"); self.lbl_p95.setObjectName("pill")
        for w in (self.lbl_class, self.lbl_face, self.lbl_mean, self.lbl_mean, self.lbl_clip, self.lbl_p95):
            meter.addWidget(w)
        meter.addStretch(1)
        left.addLayout(meter)
        self.status = QLabel("Manual mode: Auto (camera controls).")
        self.status.setObjectName("muted"); self.status.setWordWrap(True)
        left.addWidget(self.status)

        right_wrap = QWidget(); right_wrap.setFixedWidth(470)
        scroll = QScrollArea(); scroll.setWidgetResizable(True); scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidget(right_wrap)
        right = QVBoxLayout(right_wrap); right.setContentsMargins(0, 0, 6, 0); right.setSpacing(8)

        # manual controls
        ctl = QGroupBox("Manual camera controls"); g = QGridLayout(ctl); g.setSpacing(8)
        self.sp_exp = QSpinBox(); self.sp_exp.setRange(9, 625); self.sp_exp.setValue(157)
        self.sp_gain = QSpinBox(); self.sp_gain.setRange(1, 8); self.sp_gain.setValue(1)
        self.sp_bright = QSpinBox(); self.sp_bright.setRange(-64, 64); self.sp_bright.setValue(0)
        self.sp_contrast = QSpinBox(); self.sp_contrast.setRange(0, 95); self.sp_contrast.setValue(0)
        self.sp_blc = QSpinBox(); self.sp_blc.setRange(0, 3); self.sp_blc.setValue(0)
        for i, (name, w) in enumerate((("Exposure (0.1 ms units)", self.sp_exp), ("Gain", self.sp_gain),
                                       ("Brightness", self.sp_bright), ("Contrast", self.sp_contrast),
                                       ("Backlight comp", self.sp_blc))):
            g.addWidget(QLabel(name), i, 0); g.addWidget(w, i, 1)
        brow = QHBoxLayout()
        self.btn_auto = QPushButton("Auto (camera)"); self.btn_apply = QPushButton("Apply Manual")
        self.btn_apply.setObjectName("primary")
        brow.addWidget(self.btn_auto); brow.addWidget(self.btn_apply)
        g.addLayout(brow, 5, 0, 1, 2)
        self.btn_auto.clicked.connect(self._set_auto)
        self.btn_apply.clicked.connect(self._apply_manual)
        right.addWidget(ctl)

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
        b_save = QPushButton("Capture & Save Snapshot"); b_save.setObjectName("primary")
        b_save.clicked.connect(lambda: self.save_snapshot("manual"))
        b_exp = QPushButton("Export JSONL")
        b_exp.clicked.connect(self._export)
        sbtns.addWidget(b_save); sbtns.addWidget(b_exp); srow.addLayout(sbtns)
        self.table = QTableWidget(0, 9)
        self.table.setHorizontalHeaderLabels(["Time", "Label", "Light", "Face", "Mean", "Clip%", "Exp", "Gain", "Br"])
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

    def _sample(self) -> tuple[np.ndarray | None, dict, object, float | None]:
        if self.cam is None:
            return None, {}, None, None
        frame = self.cam.read()
        if frame is None:
            return None, {}, None, None
        st = FaceEngine.luma_stats(frame)
        det = None
        fl = None
        try:
            dets = self.engine.detect(frame) if self.engine is not None else []
            det = select_primary_face(dets, frame.shape[1], frame.shape[0]) if dets else None
            if det is not None:
                q = self.engine.face_quality(frame, det)
                fl = float(q.get("luma", 0.0))
        except Exception:
            pass
        return frame, st, det, fl

    def _on_tick(self) -> None:
        frame, st, det, fl = self._sample()
        if frame is None:
            return
        self.frame, self.stats, self.face_luma = frame, st, fl
        self.face_size = int(det.w) if det is not None else 0
        cls = classify_light(st)
        color = {"dark": AMBER, "normal": GREEN, "glare": RED}[cls]
        self.lbl_class.setText(f"light: {cls.upper()}")
        self.lbl_class.setStyleSheet(f"background:{CARD2}; border:1px solid {color}; border-radius:8px; padding:5px 10px; color:{color}; font-weight:700;")
        self.lbl_face.setText(f"face luma: {'—' if fl is None else f'{fl:.0f}'}")
        self.lbl_mean.setText(f"mean: {st['mean']:.0f}")
        self.lbl_clip.setText(f"clipped: {st['clipped']*100:.1f}%")
        self.lbl_p95.setText(f"p95: {st['p95']:.0f}")
        # preview annotation
        vis = frame.copy()
        if det is not None:
            x1, y1 = int(det.x), int(det.y); x2, y2 = int(det.x + det.w), int(det.y + det.h)
            col = (0, 220, 120) if cls != "glare" else (60, 60, 240)
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
            cv2.putText(vis, f"luma {fl:.0f}", (x1, max(18, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
        rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        img = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        pm = QPixmap.fromImage(img).scaled(self.preview.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                           Qt.TransformationMode.SmoothTransformation)
        self.preview.setPixmap(pm)

    def _apply_manual(self, exposure: int | None = None, gain: int | None = None,
                      brightness: int | None = None, contrast: int | None = None) -> None:
        if self.cam is None:
            return
        if exposure is not None: self.sp_exp.setValue(int(exposure))
        if gain is not None: self.sp_gain.setValue(int(gain))
        if brightness is not None: self.sp_bright.setValue(int(brightness))
        if contrast is not None: self.sp_contrast.setValue(int(contrast))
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
    def auto_tune(self, start_sun: bool = False) -> None:
        if self.cam is None or self.engine is None:
            return
        for b in (self.btn_tune, self.btn_sun, self.btn_apply, self.btn_auto):
            b.setEnabled(False)
        self.status.setText("Auto-tuning…")
        QApplication.processEvents()
        try:
            lo, hi = self.sp_lo.value(), self.sp_hi.value()
            if start_sun:
                exp, gain, br, ct = 9, 1, -32, 0
            else:
                exp = self.sp_exp.value() if self.sp_exp.isEnabled() else 157
                gain, br, ct = 1, 0, 0
            history = []
            for step in range(1, 13):
                self._apply_manual(exposure=exp, gain=gain, brightness=br, contrast=ct)
                for _ in range(3):
                    QApplication.processEvents(); time.sleep(0.06)
                self.cam.grab(2)
                # take few fresh frames, aggregate stats + face detection
                fls, stats_list, dets = [], [], []
                for _ in range(3):
                    fr, st, det, fl = self._sample()
                    if fr is not None:
                        stats_list.append(st)
                        dets.append(det)
                        if fl is not None:
                            fls.append(fl)
                if not stats_list:
                    break
                st = dict(stats_list[-1])
                if fls:
                    face_luma = float(np.median(fls))
                    st["center"] = face_luma
                else:
                    face_luma = None
                cls = classify_light(st)
                rec = self._make_record(f"auto-step-{step}", st, float(face_luma) if face_luma is not None else None,
                                        exp, gain, br, ct, cls)
                self._append_record(rec, send=True)
                history.append(rec)
                # decide
                if st["clipped"] > 0.03 or (face_luma is not None and face_luma > hi) or st["mean"] > 200:
                    if exp > 9:
                        exp = max(9, int(exp * 0.42))
                    elif br > -64:
                        br = max(-64, br - 24)
                    elif gain > 1:
                        gain -= 1
                    elif ct > 0:
                        ct = 0
                    else:
                        break
                elif (face_luma is not None and face_luma < lo) or (face_luma is None and st["center"] < lo):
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
                    self.status.setText(f"Auto-tune converged at step {step}: exposure={exp} gain={gain} brightness={br} contrast={ct} — saved as scenario.")
                    break
            else:
                best = history[-1] if history else None
            if history and "best" not in locals():
                # no converged step; keep last measured settings applied
                last = history[-1]
                self._apply_manual(exposure=last["exposure"], gain=last["gain"],
                                   brightness=last["brightness"], contrast=last["contrast"])
                self.status.setText("Auto-tune finished at sensor limits — last settings saved as scenario.")
        finally:
            for b in (self.btn_tune, self.btn_sun, self.btn_apply, self.btn_auto):
                b.setEnabled(True)
            self.sp_exp.setEnabled(False); self.sp_gain.setEnabled(False)

    # ---------------- records ----------------
    def _make_record(self, label: str, st: dict | None = None, face_luma: float | None = None,
                     exp: int | None = None, gain: int | None = None, br: int | None = None,
                     ct: int | None = None, cls: str | None = None) -> dict:
        st = st or self.stats or {}
        return {
            "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
            "epoch": time.time(),
            "user": self.user,
            "label": (self.ed_label.text().strip() or label),
            "light_class": cls or classify_light(st),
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
        }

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
        vals = [rec["timestamp"][11:19], rec["label"][:18], rec["light_class"],
                "—" if rec["face_luma"] is None else f"{rec['face_luma']:.0f}",
                f"{rec['mean']:.0f}", f"{rec['clipped']*100:.1f}",
                str(rec["exposure"]), str(rec["gain"]), str(rec["brightness"])]
        for c, v in enumerate(vals):
            self.table.setItem(row, c, QTableWidgetItem(v))
        self.table.scrollToBottom()

    def save_snapshot(self, label: str) -> None:
        rec = self._make_record(label)
        self._append_record(rec, send=True)
        self.status.setText(f"Saved scenario '{rec['label']}' at {rec['timestamp']} (light={rec['light_class']}, "
                            f"exposure={rec['exposure']}, gain={rec['gain']}). Sent to engine light-profile store.")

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
