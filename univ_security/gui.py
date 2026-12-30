"""UNIV SECURITY management app — Facial Scan + Print Scan (PyQt6/Qt6)."""
from __future__ import annotations

import getpass
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np
from PyQt6.QtCore import QPointF, QProcess, QRectF, QSize, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import (QBrush, QColor, QFont, QImage, QLinearGradient, QPainter, QPainterPath,
                         QPen, QPolygonF, QRadialGradient)
from PyQt6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QFrame, QGridLayout,
                             QHBoxLayout, QInputDialog, QLabel, QLineEdit, QListWidget, QListWidgetItem,
                             QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton,
                             QScrollArea, QSizePolicy, QStyle, QTabWidget, QToolButton, QVBoxLayout, QWidget)

from . import APP_NAME, __version__
from .cli import request
from .config import MODELS_DIR
from .fingerprints import (FINGER_LABELS, FINGER_LENGTHS, FINGER_ORDER, HAND_LAYOUT,
                            enrolled_fingers, finger_label, fingerprint_logs, load_nicknames,
                            remove_nickname, set_nickname)
from .platforms import Camera, IlluminationLease, find_camera, get_illumination

BG = "#070b18"
CARD = "#0e1629"
CARD2 = "#121d35"
BORDER = "#1e2d4d"
TEXT = "#e6f1ff"
MUTED = "#8aa2c7"
ACCENT = "#22d3ee"
GREEN = "#34d399"
RED = "#f87171"
AMBER = "#fbbf24"


class RequestWorker(QThread):
    result = pyqtSignal(dict)

    def __init__(self, payload: dict, timeout: float = 20.0, parent=None):
        super().__init__(parent)
        self.payload = payload
        self.timeout = timeout

    def run(self) -> None:
        try:
            res = request(self.payload, timeout=self.timeout)
        except Exception as exc:
            res = {"ok": False, "status": "error", "message": str(exc)}
        self.result.emit(res)


class FaceMeshWidget(QWidget):
    """Stylised 3-D face point-cloud with a sweeping scan plane."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(300, 340)
        self.state = "idle"  # idle | scanning | success | error
        self.angle = 0.0
        self.scan_y = -1.1
        self.pulse = 0.0
        self.live_canonical = None  # real per-user 468x3 mesh once captured
        self.pts, self.edges = self._build_face()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(33)

    @staticmethod
    def _build_face():
        pts: list[tuple[float, float, float]] = []
        edges: list[tuple[int, int]] = []
        grid: dict[tuple[int, int], int] = {}
        for iy in range(-15, 16):
            v = iy / 15.0
            for ix in range(-15, 16):
                u = ix / 15.0
                if (u / 0.86) ** 2 + (v / 1.04) ** 2 > 1.0:
                    continue
                taper = 1.0 - 0.32 * max(0.0, v) ** 1.6
                x = u * 0.78 * taper
                y = v * 0.98
                z = 0.42 * math.sqrt(max(0.0, 1.0 - (u / 0.88) ** 2 - (v / 1.07) ** 2))
                # nose ridge
                z += 0.24 * math.exp(-((u / 0.09) ** 2 + ((v - 0.10) / 0.20) ** 2))
                # lips
                z += 0.055 * math.exp(-(((u) / 0.38) ** 2 + ((v - 0.48) / 0.11) ** 2))
                # eye sockets (recessed) and brow ridge
                for s in (-1, 1):
                    z -= 0.095 * math.exp(-(((u - s * 0.34) / 0.14) ** 2 + ((v + 0.17) / 0.09) ** 2))
                    z += 0.04 * math.exp(-(((u - s * 0.34) / 0.20) ** 2 + ((v + 0.33) / 0.06) ** 2))
                idx = len(pts)
                pts.append((x, y, z))
                grid[(ix, iy)] = idx
                if (ix - 1, iy) in grid:
                    edges.append((grid[(ix - 1, iy)], idx))
                if (ix, iy - 1) in grid:
                    edges.append((grid[(ix, iy - 1)], idx))
        return pts, edges

    def set_state(self, state: str) -> None:
        self.state = state
        if state == "scanning":
            self.scan_y = -1.1
        self.update()

    def set_live_mesh(self, canonical) -> None:
        """Show the real captured 3D face mesh (canonical Nx3) instead of the placeholder."""
        if canonical is None:
            self.live_canonical = None
            self.update()
            return
        try:
            q = np.asarray(canonical, dtype=np.float32).reshape(-1, 3)
            if q.shape[0] < 32 or not np.isfinite(q).all():
                self.live_canonical = None
                self.update()
                return
            center = q.mean(axis=0)
            q = q - center
            scale = float(np.max(np.abs(q[:, :2])))
            if scale < 1e-4:
                scale = 1.0
            # Fit into the same [-0.8, 0.8] display volume as the placeholder.
            q = q / scale * 0.78
            # The mesh z is relative depth; amplify slightly so the relief reads in 3D.
            q[:, 2] *= 1.25
            self.live_canonical = q
        except Exception:
            self.live_canonical = None
        self.update()

    def _tick(self) -> None:
        self.pulse += 0.06
        self.angle += 0.012 if self.state == "scanning" else 0.005
        if self.state == "scanning":
            self.scan_y += 0.045
            if self.scan_y > 1.25:
                self.scan_y = -1.25
        else:
            self.scan_y = -1.25
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(self.rect()).adjusted(6, 6, -6, -6)
        # backdrop
        grad = QLinearGradient(rect.topLeft(), rect.bottomRight())
        grad.setColorAt(0.0, QColor("#0a1226"))
        grad.setColorAt(1.0, QColor("#060a16"))
        p.setPen(QPen(QColor(BORDER), 1))
        p.setBrush(QBrush(grad))
        p.drawRoundedRect(rect, 18, 18)
        glow = QRadialGradient(rect.center(), rect.width() * 0.7)
        if self.state == "success":
            base = QColor(GREEN)
        elif self.state == "error":
            base = QColor(RED)
        elif self.state == "scanning":
            base = QColor(ACCENT)
        else:
            base = QColor("#3b82f6")
        glow.setColorAt(0.0, QColor(base.red(), base.green(), base.blue(), 42))
        glow.setColorAt(1.0, QColor(0, 0, 0, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(glow))
        p.drawRoundedRect(rect, 18, 18)

        cx, cy = rect.center().x(), rect.center().y() - 6
        R = min(rect.width(), rect.height()) * 0.39
        ca, sa = math.cos(self.angle), math.sin(self.angle)
        tilt = math.sin(self.angle * 0.7) * 0.10 - 0.05
        ct, st = math.cos(tilt), math.sin(tilt)

        def project(pt):
            x, y, z = pt
            xr = x * ca + z * sa
            zr = -x * sa + z * ca
            yr = y * ct - zr * st
            zr2 = y * st + zr * ct
            k = 2.9 / (3.1 - zr2)
            return QPointF(cx + xr * R * k, cy + yr * R * k), zr2

        live = self.live_canonical is not None
        pts = self.live_canonical if live else self.pts
        edges = [] if live else self.edges
        projected = [project(pt) for pt in pts]
        # mesh edges (placeholder only; real live mesh draws dense points)
        p.setBrush(Qt.BrushStyle.NoBrush)
        for a, b in edges:
            (pa, za), (pb, zb) = projected[a], projected[b]
            alpha = int(max(16, min(75, 46 + (za + zb) * 26)))
            p.setPen(QPen(QColor(base.red(), base.green(), base.blue(), alpha), 0.8))
            p.drawLine(pa, pb)
        # scan plane glow line
        if self.state == "scanning":
            sy = cy + self.scan_y * R * 0.92
            width = rect.width() * 0.80
            lg = QLinearGradient(rect.center().x() - width / 2, sy, rect.center().x() + width / 2, sy)
            lg.setColorAt(0.0, QColor(base.red(), base.green(), base.blue(), 0))
            lg.setColorAt(0.5, QColor(base.red(), base.green(), base.blue(), 170))
            lg.setColorAt(1.0, QColor(base.red(), base.green(), base.blue(), 0))
            p.setPen(QPen(QBrush(lg), 1.6))
            p.drawLine(QPointF(rect.center().x() - width / 2, sy), QPointF(rect.center().x() + width / 2, sy))

        # points sorted back to front
        order = sorted(range(len(projected)), key=lambda i: projected[i][1])
        for i in order:
            q, z = projected[i]
            y3 = pts[i][1]
            hot = self.state == "scanning" and abs(y3 - self.scan_y) < 0.055
            radius = ((2.5 if not live else 1.9) if hot else 1.35) * (0.85 + max(0.0, z) * 0.35)
            if hot:
                col = QColor(255, 255, 255, 245)
            else:
                dim = 0.55 + 0.45 * max(0.0, min(1.0, (z + 0.4) / 0.9))
                col = QColor(int(base.red() * dim + 200 * (1 - dim)),
                             int(base.green() * dim + 200 * (1 - dim)),
                             int(base.blue() * dim + 220 * (1 - dim)), 210)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(col))
            p.drawEllipse(q, radius, radius)

        # state caption
        p.setPen(QColor(TEXT))
        f = QFont(self.font())
        f.setPointSize(10)
        f.setBold(True)
        p.setFont(f)
        caption = {"idle": "FACIAL SCAN · STANDBY", "scanning": "SCANNING…",
                   "success": "IDENTITY VERIFIED", "error": "SCAN FAILED"}[self.state]
        p.drawText(rect.adjusted(0, 0, 0, -14), Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom, caption)
        p.end()


class FingerprintWidget(QWidget):
    """Animated fingerprint ridge scan."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(260, 300)
        self.state = "idle"
        self.pos = -1.0
        self.phase = 0.0
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(33)

    def set_state(self, state: str) -> None:
        self.state = state
        if state == "scanning":
            self.pos = -1.0
        self.update()

    def _tick(self) -> None:
        self.phase += 0.05
        if self.state == "scanning":
            self.pos += 0.05
            if self.pos > 1.1:
                self.pos = -1.1
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(self.rect()).adjusted(6, 6, -6, -6)
        grad = QLinearGradient(rect.topLeft(), rect.bottomRight())
        grad.setColorAt(0.0, QColor("#160f06"))
        grad.setColorAt(1.0, QColor("#080a14"))
        p.setPen(QPen(QColor(BORDER), 1))
        p.setBrush(QBrush(grad))
        p.drawRoundedRect(rect, 18, 18)
        base = {"idle": QColor(AMBER), "scanning": QColor(255, 196, 92),
                "success": QColor(GREEN), "error": QColor(RED)}[self.state]
        glow = QRadialGradient(rect.center(), rect.width() * 0.65)
        glow.setColorAt(0.0, QColor(base.red(), base.green(), base.blue(), 40))
        glow.setColorAt(1.0, QColor(0, 0, 0, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(glow))
        p.drawRoundedRect(rect, 18, 18)

        cx, cy = rect.center().x(), rect.center().y() - 8
        clip = QPainterPath()
        clip.addRoundedRect(QRectF(cx - rect.width() * 0.30, cy - rect.height() * 0.34,
                                   rect.width() * 0.60, rect.height() * 0.68), 90, 90)
        p.save()
        p.setClipPath(clip)
        ridge_pen = QPen(base, 1.5)
        for i in range(26):
            rx = rect.width() * 0.045 + i * rect.width() * 0.022
            ry = rect.height() * 0.06 + i * rect.height() * 0.026
            path = QPainterPath()
            rect_e = QRectF(cx - rx, cy - ry + math.sin(i * 0.6) * 4, rx * 2, ry * 2)
            path.addEllipse(rect_e)
            col = QColor(base)
            alpha = 95
            if self.state == "scanning":
                # highlight ridge near the sweeping scan line
                y_line = cy + self.pos * rect.height() * 0.36
                # approximate highlight with a secondary faint overlay line below
            col.setAlpha(alpha)
            p.setPen(QPen(col, ridge_pen.widthF()))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(path)
        # core whorl
        p.setPen(QPen(QColor(base.red(), base.green(), base.blue(), 170), 2.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(QPointF(cx, cy), rect.width() * 0.055, rect.height() * 0.075)
        p.drawEllipse(QPointF(cx, cy), rect.width() * 0.085, rect.height() * 0.115)
        if self.state == "scanning":
            y_line = cy + self.pos * rect.height() * 0.38
            sc = QColor(255, 255, 255, 220)
            p.setPen(QPen(sc, 2.0))
            p.drawLine(QPointF(cx - rect.width() * 0.34, y_line), QPointF(cx + rect.width() * 0.34, y_line))
            fade = QLinearGradient(cx, y_line - 26, cx, y_line)
            fade.setColorAt(0.0, QColor(255, 210, 120, 0))
            fade.setColorAt(1.0, QColor(255, 210, 120, 65))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(fade))
            p.drawRect(QRectF(cx - rect.width() * 0.34, y_line - 26, rect.width() * 0.68, 26))
        p.restore()
        p.setPen(QColor(TEXT))
        f = QFont(self.font()); f.setPointSize(10); f.setBold(True)
        p.setFont(f)
        caption = {"idle": "PRINT SCAN · STANDBY", "scanning": "TOUCH THE SENSOR…",
                   "success": "FINGERPRINT MATCHED", "error": "SCAN FAILED"}[self.state]
        p.drawText(rect.adjusted(0, 0, 0, -14), Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom, caption)
        p.end()


class CameraPreview(QWidget):
    """Live camera preview: background blur outside primary face + dense face mesh + live simulation phases."""

    PHASE_LABELS = {
        "real": "LIVE PREVIEW", "scanning": "SCANNING FACE…", "processing": "BUILDING TEMPLATES…",
        "success": "CAPTURE COMPLETE ✓", "error": "CAPTURE FAILED",
        "glasses": "SIMULATING GLASSES…", "mask": "SIMULATING FACE MASK…",
        "aging": "SIMULATING AGING…", "dark": "SIMULATING LOW LIGHT…",
        "glare": "SIMULATING HIGH GLARE…",
    }

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(520, 380)
        self.qimg: QImage | None = None
        self.blur_qimg: QImage | None = None
        self.frame_w, self.frame_h = 640, 480
        self.det = None
        self.mesh_points = None  # real live 468x3 points from the ONNX face mesh
        self.state = "preview"
        self.phase = "real"
        self.guidance = ""
        self.sweep = 0.0
        self.pulse = 0.0
        self.mesh_pts, self.mesh_edges = FaceMeshWidget._build_face()
        # Preview performance: draw every Nth mesh point (468 -> ~117 points).
        self._mesh_stride = 4
        self._blur_dirty = True
        self._frame_dirty = False
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(33)

    @staticmethod
    def _to_qimage(rgb: np.ndarray) -> QImage:
        h, w = rgb.shape[:2]
        return QImage(np.ascontiguousarray(rgb).data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()

    def set_frame(self, frame_bgr, primary_det=None, guidance: str = "") -> None:
        if frame_bgr is None:
            return
        self.frame_h, self.frame_w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        # Blur everything that is not the primary, centred, upright face (privacy + focus).
        # Recompute blur only when the detection changes to save CPU.
        if self._blur_dirty or primary_det is not self.det:
            sigma = 6 if primary_det is not None else 2
            blurred = cv2.GaussianBlur(rgb, (0, 0), sigmaX=sigma, sigmaY=sigma)
            rgb = rgb[:, ::-1, :]
            blurred = blurred[:, ::-1, :]
            self.qimg = self._to_qimage(rgb)
            self.blur_qimg = self._to_qimage(blurred)
            self._blur_dirty = False
        else:
            # Just swap in the new sharp frame, reuse existing blur.
            rgb = rgb[:, ::-1, :]
            self.qimg = self._to_qimage(rgb)
        self.det = primary_det
        self.guidance = guidance
        self._frame_dirty = True
        self.update()

    def set_state(self, state: str) -> None:
        self.state = state
        self._blur_dirty = True
        self._frame_dirty = True
        self.update()

    def set_phase(self, phase: str) -> None:
        self.phase = phase
        self._blur_dirty = True
        self._frame_dirty = True
        self.update()

    def set_mesh(self, points) -> None:
        """Attach the real live 3D mesh (full-frame coordinates) or None."""
        self.mesh_points = points
        self._blur_dirty = True  # new mesh usually means new frame
        self._frame_dirty = True
        self.update()

    def _tick(self) -> None:
        self.sweep = (self.sweep + 0.028) % 1.0
        self.pulse += 0.08
        if self.state in ("capturing", "preview"):
            # Only repaint if new frame data arrived; avoids wasting CPU on
            # identical frames when the camera stalls.
            if self._frame_dirty:
                self._frame_dirty = False
                self.update()

    def paintEvent(self, event) -> None:
        self._frame_dirty = False
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(self.rect()).adjusted(4, 4, -4, -4)
        p.setPen(QPen(QColor(BORDER), 1))
        p.setBrush(QColor("#050914"))
        p.drawRoundedRect(rect, 16, 16)
        if self.qimg is None or self.blur_qimg is None:
            p.setPen(QColor(MUTED))
            p.drawText(rect, Qt.AlignmentFlag.AlignCenter, "Starting camera preview…")
            return
        ar = self.frame_w / max(1, self.frame_h)
        target_w = rect.width()
        target_h = target_w / ar
        if target_h > rect.height():
            target_h = rect.height()
            target_w = target_h * ar
        img_rect = QRectF(rect.center().x() - target_w / 2, rect.center().y() - target_h / 2, target_w, target_h)
        sx, sy = target_w / self.frame_w, target_h / self.frame_h

        accent = {"preview": QColor(ACCENT), "capturing": QColor("#38bdf8"),
                  "processing": QColor(AMBER), "success": QColor(GREEN), "error": QColor(RED)}[self.state]
        rounded = QPainterPath()
        rounded.addRoundedRect(rect, 16, 16)

        # base layer: blurred background (privacy / focus)
        p.save()
        p.setClipPath(rounded)
        p.drawImage(img_rect, self.blur_qimg)

        det = self.det
        if det is not None:
            mcx = img_rect.left() + (self.frame_w - (det.x + det.w / 2.0)) * sx
            mcy = img_rect.top() + (det.y + det.h / 2.0) * sy
            bw, bh = det.w * sx, det.h * sy
            focus = QPainterPath()
            focus.addEllipse(QPointF(mcx, mcy), bw * 0.60, bh * 0.62)
            # sharp primary face only
            p.save()
            p.setClipPath(focus)
            p.drawImage(img_rect, self.qimg)
            p.restore()
            # focus ring
            p.setPen(QPen(QColor(accent.red(), accent.green(), accent.blue(), 150), 1.6, Qt.PenStyle.DashLine))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(QPointF(mcx, mcy), bw * 0.60, bh * 0.62)

            # ---- live simulation visuals (preview only) -----------------
            if self.phase == "glasses":
                kps = det.landmarks
                ex = []
                for idx in (0, 1):
                    lm = kps[idx]
                    qx = img_rect.left() + (self.frame_w - lm[0]) * sx
                    qy = img_rect.top() + lm[1] * sy
                    ex.append(QPointF(qx, qy))
                if len(ex) == 2:
                    lens_w = max(18.0, bw * 0.26)
                    lens_h = max(12.0, bh * 0.13)
                    p.setBrush(QColor(20, 24, 34, 70))
                    p.setPen(QPen(QColor(15, 18, 28, 235), 2.4))
                    for e in ex:
                        p.drawRoundedRect(QRectF(e.x() - lens_w / 2, e.y() - lens_h / 2, lens_w, lens_h), 6, 6)
                    p.drawLine(QPointF(ex[0].x() + lens_w / 2, ex[0].y()),
                               QPointF(ex[1].x() - lens_w / 2, ex[1].y()))
                    # lens glare streaks
                    p.setPen(QPen(QColor(255, 255, 255, 110), 1.6))
                    for e in ex:
                        p.drawLine(QPointF(e.x() - lens_w * 0.25, e.y() + lens_h * 0.25),
                                   QPointF(e.x() + lens_w * 0.05, e.y() - lens_h * 0.30))
            elif self.phase == "mask":
                mask_pts = QPolygonF([
                    QPointF(mcx - bw * 0.42, mcy + bh * 0.02),
                    QPointF(mcx + bw * 0.42, mcy + bh * 0.02),
                    QPointF(mcx + bw * 0.38, mcy + bh * 0.56),
                    QPointF(mcx - bw * 0.38, mcy + bh * 0.56),
                ])
                p.setPen(QPen(QColor(130, 160, 195, 220), 1.8))
                p.setBrush(QColor(190, 208, 225, 185))
                p.drawPolygon(mask_pts)
                p.setPen(QPen(QColor(150, 175, 205, 170), 1.2))
                p.drawLine(QPointF(mcx - bw * 0.34, mcy + bh * 0.22), QPointF(mcx + bw * 0.34, mcy + bh * 0.22))
                p.drawLine(QPointF(mcx - bw * 0.36, mcy + bh * 0.40), QPointF(mcx + bw * 0.36, mcy + bh * 0.40))
            elif self.phase == "aging":
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(170, 165, 160, 65))
                p.drawEllipse(QPointF(mcx, mcy), bw * 0.58, bh * 0.60)
                p.setPen(QPen(QColor(70, 60, 55, 165), 1.4))
                for dy in (-0.34, -0.29, -0.24):
                    p.drawLine(QPointF(mcx - bw * 0.22, mcy + bh * dy), QPointF(mcx + bw * 0.22, mcy + bh * dy))
                for s in (-1, 1):
                    p.drawLine(QPointF(mcx + s * bw * 0.22, mcy - bh * 0.05),
                               QPointF(mcx + s * bw * 0.31, mcy - bh * 0.09))
                    p.drawLine(QPointF(mcx + s * bw * 0.20, mcy + bh * 0.16),
                               QPointF(mcx + s * bw * 0.27, mcy + bh * 0.26))

            # ---- live 468-point 3D face mesh overlay ---------------------
            mesh_accent = QColor(accent)
            if self.mesh_points is not None and len(self.mesh_points) > 0:
                pts = np.asarray(self.mesh_points, dtype=np.float32).reshape(-1, 3)
                zspan = float(np.percentile(pts[:, 2], 95) - np.percentile(pts[:, 2], 5)) if len(pts) > 8 else 1.0
                # Batch all mesh points into a single path for one draw call.
                p.setPen(Qt.PenStyle.NoPen)
                p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
                mesh_path = QPainterPath()
                for i in range(0, len(pts), self._mesh_stride):
                    x, y, z = pts[i]
                    if not np.isfinite([x, y, z]).all():
                        continue
                    if x < 0 or y < 0 or x > self.frame_w or y > self.frame_h:
                        continue
                    px = img_rect.left() + (self.frame_w - x) * sx
                    py = img_rect.top() + y * sy
                    depth = float(np.clip((z - np.percentile(pts[:, 2], 5)) / max(zspan, 1e-3), 0.0, 1.0))
                    a = int(90 + 135 * depth)
                    r = 1.15 + 0.75 * depth
                    col = QColor(mesh_accent.red(), mesh_accent.green(), mesh_accent.blue(), a)
                    p.setBrush(QBrush(col))
                    mesh_path.addEllipse(QPointF(px, py), r, r)
                p.drawPath(mesh_path)
                p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            else:
                # stylised fallback while the mesh model warms up
                for (x, y, z) in self.mesh_pts:
                    px = mcx + (x / 0.86) * bw * 0.52
                    py = mcy + (y / 1.04) * bh * 0.52
                    if abs(x / 0.80) ** 2 + abs(y / 1.02) ** 2 > 1.0:
                        continue
                    a = int(max(40, min(205, 120 + z * 160)))
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(QColor(mesh_accent.red(), mesh_accent.green(), mesh_accent.blue(), a))
                    r = 1.55 if z > 0.25 else 1.15
                    p.drawEllipse(QPointF(px, py), r, r)

            # ---- animated scan sweep always visible on the face ---------
            if self.state in ("capturing", "processing"):
                scan_y = mcy - bh * 0.55 + self.sweep * bh * 1.10
                grad = QLinearGradient(0, scan_y - 26, 0, scan_y)
                grad.setColorAt(0.0, QColor(accent.red(), accent.green(), accent.blue(), 0))
                grad.setColorAt(1.0, QColor(accent.red(), accent.green(), accent.blue(), 125))
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QBrush(grad))
                p.drawRect(QRectF(mcx - bw * 0.55, scan_y - 26, bw * 1.10, 26))
                p.setPen(QPen(QColor(255, 255, 255, 235), 2.0))
                p.drawLine(QPointF(mcx - bw * 0.55, scan_y), QPointF(mcx + bw * 0.55, scan_y))

            # ---- full-frame simulation effects --------------------------
            if self.phase == "dark":
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(4, 10, 24, 150))
                p.drawRect(img_rect)
            elif self.phase == "glare":
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(255, 255, 245, 120))
                p.drawRect(img_rect)
                p.setBrush(QColor(255, 255, 255, 60))
                p.drawRect(img_rect)
        else:
            # no primary face: light tint only so user can still see themselves
            # and position correctly (dark overlay hid the face and looked like
            # the scanner wasn't picking it up).
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(4, 8, 18, 55))
            p.drawRect(img_rect)
            p.setPen(QColor(MUTED))
            p.drawText(img_rect, Qt.AlignmentFlag.AlignCenter, "Position your face in the centre")
        p.restore()

        # top-left status ribbon
        label = self.PHASE_LABELS.get(self.phase if self.phase != "real" else self.state,
                                      self.PHASE_LABELS.get(self.state, "LIVE PREVIEW"))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(0, 0, 0, 165))
        p.drawRoundedRect(QRectF(rect.left() + 14, rect.top() + 14, 265, 30), 9, 9)
        p.setPen(accent)
        f = QFont(self.font()); f.setPointSize(9); f.setBold(True); p.setFont(f)
        p.drawText(QRectF(rect.left() + 24, rect.top() + 14, 250, 30),
                   Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, label)

        # bottom guidance ribbon
        if self.guidance and self.state not in ("success", "error", "processing"):
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(0, 0, 0, 175))
            gw = min(rect.width() - 28, max(260, 14 + len(self.guidance) * 7.2))
            p.drawRoundedRect(QRectF(rect.center().x() - gw / 2, rect.bottom() - 44, gw, 30), 9, 9)
            p.setPen(QColor(TEXT))
            f2 = QFont(self.font()); f2.setPointSize(10); f2.setBold(True); p.setFont(f2)
            p.drawText(QRectF(rect.left(), rect.bottom() - 44, rect.width(), 30),
                       Qt.AlignmentFlag.AlignCenter, self.guidance)
        p.end()


class FaceProcessWorker(QThread):
    done = pyqtSignal(list, str)

    def __init__(self, engine, frames, condition: str, parent=None):
        super().__init__(parent)
        self.engine = engine
        self.frames = frames
        self.condition = condition

    def run(self) -> None:
        try:
            cands = []
            from .vision import select_primary_face, landmark_geometry
            for fr in self.frames:
                work, dets, _method = self.engine.detect_best(fr, thorough=False)
                det = select_primary_face(dets, work.shape[1], work.shape[0]) if dets else None
                if det is None:
                    continue
                q = self.engine.face_quality(work, det)
                if not q["ok"] or q["size"] < 72 or q["luma"] < 14 or q["sharpness"] < 4.0:
                    continue
                cands.append((q["sharpness"], work, det))
            if not cands:
                self.done.emit([], "No clear face was captured. Try again with even lighting.")
                return
            cands.sort(key=lambda x: x[0], reverse=True)
            chosen = cands[:5]
            records = []
            best_aligned = None
            geom_best = None
            mesh_count = 0
            for _, fr, det in chosen:
                geom = landmark_geometry(det.landmarks)
                if geom_best is None:
                    geom_best = geom
                views, _fill, _q, _cinfo = self.engine.embedding_views(fr, det)
                mesh = self.engine.face_mesh(fr, det)
                for tag, aligned, emb in views:
                    if tag == "raw" and best_aligned is None:
                        best_aligned = aligned
                    cond = self.condition if tag == "raw" else f"{self.condition}+{tag}"
                    rec = {"embedding": emb.tolist(), "condition": cond[:32],
                           "source": "gui_real", "geometry": geom.tolist()}
                    # Attach one encrypted-packet mesh + dense texture record per real frame.
                    if tag == "raw" and mesh is not None:
                        rec["mesh"] = np.asarray(mesh[1], dtype=np.float32).reshape(-1).round(5).tolist()
                        try:
                            rec["texture"] = self.engine.face_texture(self.engine.align(fr, det.landmarks))
                        except Exception:
                            rec["texture"] = []
                        mesh_count += 1
                    records.append(rec)
            if best_aligned is not None:
                for tag, var in self.engine.simulate_variants(best_aligned):
                    emb = self.engine.embed(var)
                    rec = {"embedding": emb.tolist(), "condition": tag, "source": "gui_sim"}
                    if geom_best is not None:
                        rec["geometry"] = geom_best.tolist()
                    records.append(rec)
            self.done.emit(records, "")
        except Exception as exc:
            self.done.emit([], f"Processing failed: {exc}")


class FaceEnrollWizard(QDialog):
    """Live visual Facial Scan enrollment dialog with guidance, focus blur, dense mesh and live simulations."""

    PHASES = [
        ("real", 2.0, "1/6  Capturing your real face"),
        ("glasses", 0.9, "2/6  Simulating glasses look"),
        ("mask", 0.9, "3/6  Simulating face mask"),
        ("aging", 0.9, "4/6  Simulating aging"),
        ("dark", 0.9, "5/6  Simulating low light (screen light)"),
        ("glare", 0.9, "6/6  Simulating high glare"),
    ]

    def __init__(self, parent, user: str, condition: str = "plain", append: bool = False):
        super().__init__(parent)
        self.user = user
        self.condition = condition
        self.append = append
        self.engine = None
        self.cam: Camera | None = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._on_frame)
        self.phase = "init"
        self.phase_name = "real"
        self.collected: list = []
        self.capture_start = 0.0
        self.capture_duration = sum(p[1] for p in self.PHASES)
        self.last_collect = 0.0
        self.face_streak = 0
        self.worker: FaceProcessWorker | None = None
        self.req_worker: RequestWorker | None = None
        self.flash = None            # LightStageOverlay during the first ~0.75 s
        self.flash_start = 0.0
        self.live_mesh_count = 0
        self.dark_light_active = False
        self.illum_lease: IlluminationLease | None = None
        self.light_ring = None
        self._dark_hits = 0
        # Detection runs every frame by default; skip every other frame to save CPU.
        self._detect_skip = 0
        self._cached_dets: list = []
        self._cached_work_frame = None

        self.setWindowTitle("Facial Scan Setup — UNIV SECURITY")
        self.resize(1020, 660)
        self.setStyleSheet(f"QDialog {{ background: {BG}; color: {TEXT}; }} QLabel {{ color: {TEXT}; }}"
                           f" QPushButton {{ background: {CARD2}; border: 1px solid {BORDER}; border-radius: 10px; padding: 10px 14px; color: {TEXT}; font-weight: 600; }}"
                           f" QPushButton#primary {{ background: #0e7490; border-color: {ACCENT}; color: white; }}"
                           f" QProgressBar {{ background: {CARD2}; border: 1px solid {BORDER}; border-radius: 8px; text-align: center; color: {TEXT}; height: 18px; }}"
                           f" QProgressBar::chunk {{ background: {ACCENT}; border-radius: 7px; }}")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 18); lay.setSpacing(12)
        hdr = QLabel("Facial Scan Setup")
        hdr.setStyleSheet(f"font-size: 20px; font-weight: 800; color: {TEXT};")
        lay.addWidget(hdr)
        row = QHBoxLayout(); row.setSpacing(16)
        self.preview = CameraPreview()
        row.addWidget(self.preview, 1)

        side = QVBoxLayout(); side.setSpacing(10)
        self.mesh = FaceMeshWidget()
        self.mesh.setMinimumSize(280, 300)
        side.addWidget(self.mesh, 1)
        self.step_label = QLabel("Preparing camera and face scanner…")
        self.step_label.setWordWrap(True)
        self.step_label.setStyleSheet("font-size: 14px; font-weight: 600;")
        side.addWidget(self.step_label)
        self.progress = QProgressBar(); self.progress.setRange(0, 100); self.progress.setValue(0)
        side.addWidget(self.progress)
        self.hint = QLabel("The person looking straight at the camera is kept in focus; other faces/background are blurred and ignored. "
                           "The live 468-point 3D mesh is built on-device while you hold still. A brief screen colour/dot light burst "
                           "helps in dim/coloured light; glasses, mask, aging, low light and glare anchors are then generated and saved "
                           "as encrypted numeric templates — no photos are stored.")
        self.hint.setWordWrap(True); self.hint.setStyleSheet(f"color: {MUTED}; font-size: 12px;")
        side.addWidget(self.hint)
        brow = QHBoxLayout()
        self.btn_main = QPushButton("Start Scan")
        self.btn_main.setObjectName("primary")
        self.btn_close = QPushButton("Cancel")
        brow.addWidget(self.btn_main); brow.addWidget(self.btn_close)
        side.addLayout(brow)
        row.addLayout(side, 0)
        lay.addLayout(row, 1)

        self.btn_main.clicked.connect(self._main_action)
        self.btn_close.clicked.connect(self.reject)
        QTimer.singleShot(80, self._init_camera)

    # -- lifecycle --------------------------------------------------------
    def _init_camera(self) -> None:
        self._deactivate_dark_light()
        self._dark_hits = 0
        try:
            from .vision import FaceEngine
            if self.engine is None:
                self.engine = FaceEngine(MODELS_DIR)
            self.cam = Camera(device=find_camera())
            self.cam.open()
            self.cam.set_auto()
            self.cam.grab(3)
            self.phase = "preview"
            self.preview.set_state("preview")
            self.preview.set_phase("real")
            self.preview.set_mesh(None)
            self.mesh.set_live_mesh(None)
            self.mesh.set_state("idle")
            self.btn_main.setEnabled(True); self.btn_main.setText("Start Scan")
            self.step_label.setText("Position your face in the frame — the live 3D mesh starts when you are centred and at the right distance.")
            self.timer.start(33)
        except Exception as exc:
            self.phase = "error"
            self.preview.set_state("error"); self.mesh.set_state("error")
            self.step_label.setText(f"Camera/scanner unavailable: {exc}. Close other apps using the webcam and retry.")
            self.btn_main.setEnabled(True); self.btn_main.setText("Retry")

    def _activate_dark_light(self) -> None:
        """Dark-room preview: max panel brightness + a bright white ring light."""
        if self.dark_light_active:
            return
        self.dark_light_active = True
        try:
            lease = IlluminationLease(get_illumination())
            lease.boost()
            self.illum_lease = lease
        except Exception:
            self.illum_lease = None
        try:
            from .lightstage import LightRingOverlay
            ring = LightRingOverlay()
            ring.start(self)
            self.light_ring = ring
        except Exception:
            self.light_ring = None
        self.step_label.setText("Low light detected — screen at highest brightness with white ring light. Position your face in the frame…")

    def _deactivate_dark_light(self) -> None:
        ring, self.light_ring = self.light_ring, None
        if ring is not None:
            try:
                ring.stop()
            except Exception:
                pass
        lease, self.illum_lease = self.illum_lease, None
        if lease is not None:
            try:
                lease.restore()
            except Exception:
                pass
        self.dark_light_active = False

    @staticmethod
    def _guidance(det, frame_w: int, frame_h: int) -> tuple[str, bool]:
        """Return (instruction text, ready_to_scan)."""
        if det is None:
            return ("Position your face in the frame and look at the camera", False)
        ratio = det.w / max(1, frame_w)
        cx, cy = det.center
        dx = abs(cx - frame_w / 2.0) / frame_w
        dy = abs(cy - frame_h * 0.47) / frame_h
        if ratio < 0.22:
            return ("Too far — move closer to the camera", False)
        if ratio > 0.60:
            return ("Too close — move a little farther back", False)
        if dx > 0.16 or dy > 0.20:
            return ("Center your face in the frame", False)
        return ("Hold still — starting Facial Scan…", True)

    def _on_frame(self) -> None:
        if self.cam is None or self.phase not in ("preview", "capturing"):
            return
        frame = self.cam.read()
        if frame is None:
            return
        # Detect a dark / poorly lit room immediately and light the face with max
        # panel brightness plus a white ring around the screen before requiring
        # face detection. Uses full-frame mean (ambient) plus center p95 (face
        # region) so backlit scenes and generally dim rooms both trigger.
        try:
            from .vision import FaceEngine
            st = FaceEngine.luma_stats(frame)
        except Exception:
            st = {"mean": 255.0, "p95": 255.0, "center": 255.0}
        if not self.dark_light_active and (st["mean"] < 85.0 or st["center"] < 90.0):
            self._dark_hits += 1
            if self._dark_hits >= 1:
                self._activate_dark_light()
        elif not self.dark_light_active:
            self._dark_hits = 0
        work_frame = frame
        dets = []
        if self.engine is not None:
            try:
                # Detect every other frame to save CPU; reuse last detection in between.
                if self._detect_skip <= 0:
                    work_frame, dets, _method = self.engine.detect_best(
                        frame, thorough=bool(self.dark_light_active))
                    self._cached_dets = dets
                    self._cached_work_frame = work_frame
                    self._detect_skip = 2
                else:
                    self._detect_skip -= 1
                    dets = self._cached_dets
                    work_frame = self._cached_work_frame if self._cached_work_frame is not None else frame
            except Exception:
                dets = []
        primary = None
        live_mesh = None
        if self.engine is not None and dets:
            from .vision import select_primary_face
            primary = select_primary_face(dets, frame.shape[1], frame.shape[0])
        if primary is not None and self.engine is not None:
            live_mesh = self.engine.face_mesh(work_frame, primary)
        guide, ready = self._guidance(primary, frame.shape[1], frame.shape[0]) if self.phase == "preview" else ("", True)
        # In dark mode show the brightened work_frame so the user can see
        # themselves through the ring light instead of a near-black preview.
        preview_frame = work_frame if self.dark_light_active else frame
        self.preview.set_frame(preview_frame, primary, guide)
        self.preview.set_mesh(live_mesh[0] if live_mesh is not None else None)
        if live_mesh is not None:
            self.mesh.set_live_mesh(live_mesh[1])
        if self.phase == "preview":
            if ready and primary is not None:
                self.face_streak += 1
                if self.dark_light_active:
                    self.step_label.setText("Low light — brightest screen + white ring light active. Hold still, starting Facial Scan…")
                else:
                    self.step_label.setText(guide)
                # In dark mode fewer consecutive frames are needed because the
                # camera auto-exposure is still settling after the brightness boost.
                need_streak = 2 if self.dark_light_active else 3
                if self.face_streak >= need_streak:
                    self._begin_capture()
            else:
                self.face_streak = 0
                if self.dark_light_active:
                    self.step_label.setText("Low light — brightest screen + white ring light active. " + guide)
                else:
                    self.step_label.setText(guide)
        elif self.phase == "capturing":
            now = time.monotonic()
            elapsed = now - self.capture_start
            # Active screen light stage during the first part of the live capture.
            # In a dark room the white ring stays on as the light source instead.
            if self.flash is not None:
                if elapsed < 0.72:
                    from .lightstage import PATTERNS
                    idx = min(len(PATTERNS) - 1, int(elapsed / 0.10))
                    self.flash.set_pattern(PATTERNS[idx][0])
                else:
                    self._stop_flash()
            if primary is not None and now - self.last_collect >= 0.06:
                try:
                    use_frame = frame
                    q = self.engine.face_quality(use_frame, primary)
                    if self.dark_light_active and q["luma"] < 20.0:
                        wq = self.engine.face_quality(work_frame, primary)
                        if wq["luma"] >= 20.0:
                            use_frame, q = work_frame, wq
                    # Dark mode: looser quality gates while the camera AE settles
                    # and the ring light builds up face illumination.
                    if self.dark_light_active:
                        min_size = 48
                        min_sharp = 2.5
                        min_luma = 8
                    else:
                        min_size = 72
                        min_sharp = 4.0
                        min_luma = 16
                    if (q["ok"] and q["size"] >= min_size and q["sharpness"] >= min_sharp
                            and min_luma <= q["luma"] <= 245):
                        self.collected.append(use_frame)
                        self.last_collect = now
                        if live_mesh is not None:
                            self.live_mesh_count += 1
                except Exception:
                    pass
            # determine active simulation phase
            acc = 0.0
            phase_key = "real"
            phase_label = self.PHASES[0][2]
            for key, dur, label in self.PHASES:
                if elapsed < acc + dur:
                    phase_key, phase_label = key, label
                    break
                acc += dur
            if phase_key != self.phase_name:
                self.phase_name = phase_key
                self.preview.set_phase(phase_key)
                self.mesh.set_state("scanning")
            self.progress.setValue(int(min(100, 100 * elapsed / self.capture_duration)))
            self.step_label.setText(phase_label + ("… (white ring light active)" if self.dark_light_active else "…"))
            if elapsed >= self.capture_duration:
                self._finish_capture()

    def _stop_flash(self) -> None:
        if self.flash is not None:
            try:
                self.flash.stop()
            except Exception:
                pass
            self.flash = None

    def _begin_capture(self) -> None:
        self.phase = "capturing"
        self.phase_name = "real"
        self.capture_start = time.monotonic()
        self.collected = []
        self.last_collect = 0.0
        self.live_mesh_count = 0
        self.preview.set_state("capturing")
        self.preview.set_phase("real")
        self.mesh.set_state("scanning")
        self.step_label.setText(self.PHASES[0][2] + "…")
        self.btn_main.setEnabled(False)
        self.progress.setValue(0)
        if self.dark_light_active:
            # Keep the white ring / max backlight as the light source (already visible).
            self.flash = None
            return
        try:
            from .lightstage import LightStageOverlay
            self.flash = LightStageOverlay(self)
            self.flash.start()
            self.flash.set_pattern("white")
        except Exception:
            self.flash = None

    def _finish_capture(self) -> None:
        self._stop_flash()
        self._deactivate_dark_light()
        self.phase = "processing"
        self.timer.stop()
        try:
            self.cam.close()
        except Exception:
            pass
        if not self.collected:
            self._fail("No usable frames were captured. Please try again with better lighting and keep your face centred.")
            return
        self.preview.set_state("processing")
        self.mesh.set_state("scanning")
        self.step_label.setText("Building live 3D mesh and lighting-invariant templates (colour casts + dark/glare/glasses/mask/aging)…")
        self.worker = FaceProcessWorker(self.engine, list(self.collected), self.condition, self)
        self.worker.done.connect(self._records_ready)
        self.worker.start()

    def _records_ready(self, records: list, err: str) -> None:
        if err or not records:
            self._fail(err or "Processing failed.")
            return
        self.step_label.setText("Saving templates to the system daemon…")
        self.req_worker = RequestWorker({"cmd": "save_enroll", "user": self.user,
                                         "records": records, "condition": self.condition,
                                         "append": self.append}, 15.0, self)
        self.req_worker.result.connect(self._save_done)
        self.req_worker.start()

    def _save_done(self, res: dict) -> None:
        if res.get("ok"):
            self.phase = "done"
            self.preview.set_state("success")
            self.mesh.set_state("success")
            self.progress.setValue(100)
            self.step_label.setText(
                f"Facial Scan ready ✓ — {res.get('real', 0)} live lighting views + {res.get('simulated', 0)} simulated templates, "
                f"{res.get('meshes', 0)} live 3D meshes encrypted ({res.get('anchors', 0)} anchors, "
                f"geometry {res.get('geometry_anchors', 0)})."
            )
            self.btn_main.setEnabled(True); self.btn_main.setText("Done")
            self.btn_close.setText("Close")
        else:
            self._fail(res.get("message", "Could not save templates.") + " " + str(res.get("detail", "")))

    def _fail(self, msg: str) -> None:
        self._stop_flash()
        self._deactivate_dark_light()
        self.phase = "error"
        self.preview.set_state("error")
        self.mesh.set_state("error")
        self.step_label.setText(msg)
        self.btn_main.setEnabled(True); self.btn_main.setText("Retry")

    def _main_action(self) -> None:
        if self.phase == "done":
            self.accept()
            return
        if self.phase == "error" or (self.phase == "preview" and self.cam is None):
            self.phase = "init"
            self.progress.setValue(0)
            self.btn_main.setEnabled(False)
            self.step_label.setText("Preparing camera and face scanner…")
            self._init_camera()
            return
        if self.phase == "preview" and self.cam is not None:
            self._begin_capture()

    def done(self, r: int) -> None:
        self._stop_flash()
        self._deactivate_dark_light()
        self.timer.stop()
        if self.cam is not None:
            try:
                self.cam.close()
            except Exception:
                pass
        super().done(r)

    def reject(self) -> None:
        self._stop_flash()
        self._deactivate_dark_light()
        self.timer.stop()
        if self.cam is not None:
            try:
                self.cam.close()
            except Exception:
                pass
        super().reject()


class FingerprintHandWidget(QWidget):
    """Two-hand, ten-finger selector.

    Empty fingers show a green plus badge; enrolled fingers show an amber redo
    badge.  Clicking a finger emits its fprintd name.  The hand is drawn with
    QPainter so it needs no image assets and scales cleanly.
    """

    fingerClicked = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(580, 340)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._enrolled: set[str] = set()
        self._nicknames: dict[str, str] = {}
        self._hovered: str | None = None
        self._selected: str | None = None

    # -- state ------------------------------------------------------------
    def set_state(self, enrolled, nicknames: dict[str, str] | None = None) -> None:
        self._enrolled = {str(f) for f in (enrolled or []) if f in FINGER_LABELS}
        self._nicknames = dict(nicknames or {})
        self.update()

    def set_selected(self, finger: str | None) -> None:
        self._selected = finger if finger in FINGER_LABELS else None
        self.update()

    def badge_state(self, finger: str) -> str:
        return "enrolled" if finger in self._enrolled else "empty"

    # -- geometry ---------------------------------------------------------
    def finger_slots(self) -> dict[str, dict]:
        w, h = max(self.width(), 1), max(self.height(), 1)
        margin_x = w * 0.035
        gap = w * 0.035
        hand_w = (w - 2.0 * margin_x - gap) / 2.0
        top = h * 0.045
        bottom = h * 0.955
        palm_top = top + (bottom - top) * 0.50
        palm_bottom = bottom - (bottom - top) * 0.08
        slots: dict[str, dict] = {}
        for hi, (_side, _title, fingers) in enumerate(HAND_LAYOUT):
            hand_x = margin_x + hi * (hand_w + gap)
            slot_w = hand_w / 5.0
            cap_w = slot_w * 0.62
            for i, name in enumerate(fingers):
                cx = hand_x + slot_w * (i + 0.5)
                length = FINGER_LENGTHS.get(name, 0.8)
                finger_span = (palm_top - top) * 0.96
                f_top = palm_top - finger_span * length + (bottom - top) * 0.06
                rect = QRectF(cx - cap_w / 2.0, f_top, cap_w,
                              (palm_top - f_top) + (palm_bottom - palm_top) * 0.22)
                radius = max(10.0, min(17.0, cap_w * 0.34))
                badge_c = QPointF(cx, f_top + max(radius + 10.0, rect.height() * 0.34))
                slots[name] = {
                    "rect": rect, "hit": rect.adjusted(-4, -4, 4, 8),
                    "badge_center": badge_c, "badge_radius": radius,
                    "hand_id": _side, "hand_rect": QRectF(hand_x, top, hand_w, palm_bottom - top),
                    "palm": QRectF(hand_x + hand_w * 0.11, palm_top, hand_w * 0.78, palm_bottom - palm_top),
                    "label_y": bottom - (bottom - top) * 0.02,
                }
        return slots

    def slot_at(self, pos: QPointF) -> str | None:
        slots = self.finger_slots()
        for name, slot in slots.items():
            if slot["hit"].contains(pos):
                return name
        best, best_d = None, 1e9
        for name, slot in slots.items():
            c = slot["rect"].center()
            d = (c.x() - pos.x()) ** 2 + (c.y() - pos.y()) ** 2
            if d < best_d:
                best, best_d = name, d
        return best if best_d <= 28.0 ** 2 else None

    # -- mouse ------------------------------------------------------------
    def mouseMoveEvent(self, event) -> None:
        name = self.slot_at(event.position())
        if name != self._hovered:
            self._hovered = name
            self.update()
        if name:
            nick = self._nicknames.get(name)
            state = "enrolled — click to redo / replace samples" if name in self._enrolled else "empty — click to enroll"
            title = finger_label(name) + (f" · “{nick}”" if nick else "")
            self.setToolTip(f"{title} — {state}")
        else:
            self.setToolTip("")
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = None
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            name = self.slot_at(event.position())
            if name:
                self._selected = name
                self.update()
                self.fingerClicked.emit(name)
                event.accept()
                return
        super().mousePressEvent(event)

    # -- drawing ----------------------------------------------------------
    @staticmethod
    def _draw_plus(p: QPainter, cx: float, cy: float, r: float, color: QColor) -> None:
        pen = QPen(color, max(2.2, r * 0.28))
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        arm = r * 0.52
        p.drawLine(QPointF(cx - arm, cy), QPointF(cx + arm, cy))
        p.drawLine(QPointF(cx, cy - arm), QPointF(cx, cy + arm))

    @staticmethod
    def _draw_redo(p: QPainter, cx: float, cy: float, r: float, color: QColor) -> None:
        pen = QPen(color, max(2.2, r * 0.25))
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        arc_r = r * 0.52
        arc_rect = QRectF(cx - arc_r, cy - arc_r, arc_r * 2.0, arc_r * 2.0)
        # Mostly complete circular arrow with a clear arrowhead on the right.
        p.drawArc(arc_rect, 55 * 16, 285 * 16)
        ang = math.radians(55.0)
        ex, ey = cx + arc_r * math.cos(ang), cy - arc_r * math.sin(ang)
        # Arrowhead pointing down/right at the arc end.
        head = QPainterPath()
        head.moveTo(ex + r * 0.38, ey + r * 0.16)
        head.lineTo(ex - r * 0.28, ey - r * 0.05)
        head.lineTo(ex - r * 0.02, ey - r * 0.42)
        head.closeSubpath()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(color))
        p.drawPath(head)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()
        if w <= 0 or h <= 0:
            return
        slots = self.finger_slots()
        enabled = self.isEnabled()
        # Main card background.
        card = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        grad = QLinearGradient(card.topLeft(), card.bottomRight())
        grad.setColorAt(0.0, QColor("#0c1529"))
        grad.setColorAt(1.0, QColor("#080e1e"))
        p.setPen(QPen(QColor(BORDER), 1))
        p.setBrush(QBrush(grad))
        p.drawRoundedRect(card, 16, 16)

        # Draw each hand's palm, fingers and badges.
        for side, title, fingers in HAND_LAYOUT:
            first = slots[fingers[0]]
            hand_rect = first["hand_rect"]
            palm_rect = first["palm"]
            # Palm.
            skin = QLinearGradient(palm_rect.topLeft(), palm_rect.bottomRight())
            skin.setColorAt(0.0, QColor("#213554") if enabled else QColor("#1a2233"))
            skin.setColorAt(1.0, QColor("#16263f") if enabled else QColor("#121928"))
            p.setPen(QPen(QColor("#3f5a85"), 1.4))
            p.setBrush(QBrush(skin))
            p.drawRoundedRect(palm_rect, palm_rect.width() * 0.24, palm_rect.width() * 0.24)
            # Wrist / small label.
            p.setPen(QColor(MUTED))
            f = QFont(self.font()); f.setPointSize(9); f.setBold(True)
            p.setFont(f)
            p.drawText(QRectF(hand_rect.left(), palm_rect.bottom() + 2,
                              hand_rect.width(), max(16.0, h * 0.055)),
                       Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
                       title.upper())
            for name in fingers:
                slot = slots[name]
                rect = slot["rect"]
                enrolled = name in self._enrolled
                hovered = name == self._hovered
                selected = name == self._selected
                if selected:
                    glow = QColor(ACCENT)
                    glow.setAlpha(38)
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(QBrush(glow))
                    p.drawRoundedRect(rect.adjusted(-5, -5, 5, 5), 24, 24)
                fgrad = QLinearGradient(rect.topLeft(), rect.bottomLeft())
                if enrolled:
                    fgrad.setColorAt(0.0, QColor("#4a3414") if enabled else QColor("#2a2419"))
                    fgrad.setColorAt(1.0, QColor("#2a2a3d") if enabled else QColor("#1b1e2b"))
                    border = QColor(AMBER) if enabled else QColor("#705f45")
                else:
                    fgrad.setColorAt(0.0, QColor("#244063") if enabled else QColor("#1c283b"))
                    fgrad.setColorAt(1.0, QColor("#182b46") if enabled else QColor("#141d2c"))
                    border = QColor("#44628f") if enabled else QColor("#35415a")
                if hovered:
                    border = QColor(ACCENT) if enabled else border
                pen = QPen(border, 2.0 if selected else 1.4)
                p.setPen(pen)
                p.setBrush(QBrush(fgrad))
                radius = rect.width() * 0.48
                p.drawRoundedRect(rect, radius, radius)
                # Badge: green plus for empty, amber circular redo arrow for enrolled.
                bc = slot["badge_center"]
                br = slot["badge_radius"]
                badge_rect = QRectF(bc.x() - br, bc.y() - br, br * 2.0, br * 2.0)
                badge_col = QColor("#22c55e") if not enrolled else QColor("#f59e0b")
                if not enabled:
                    badge_col = QColor(badge_col.red() // 2 + 20, badge_col.green() // 2 + 20,
                                       badge_col.blue() // 2 + 20)
                if enrolled:
                    halo = QColor(245, 158, 11, 58 if enabled else 24)
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(QBrush(halo))
                    p.drawEllipse(QRectF(bc.x() - br * 1.45, bc.y() - br * 1.45, br * 2.9, br * 2.9))
                p.setPen(QPen(QColor(255, 255, 255, 170 if enabled else 70), 1.2))
                p.setBrush(QBrush(badge_col))
                p.drawEllipse(badge_rect)
                icon_col = QColor(255, 255, 255, 255 if enabled else 130)
                if enrolled:
                    self._draw_redo(p, bc.x(), bc.y(), br, icon_col)
                else:
                    self._draw_plus(p, bc.x(), bc.y(), br, icon_col)
                # Tiny nickname caption under the badge if one is set.
                nick = self._nicknames.get(name)
                if nick:
                    p.setPen(QColor(AMBER if enrolled else MUTED))
                    f2 = QFont(self.font()); f2.setPointSize(8)
                    p.setFont(f2)
                    short = nick if len(nick) <= 10 else nick[:9] + "…"
                    p.drawText(QRectF(rect.left() - 8, bc.y() + br + 2, rect.width() + 16, 16),
                               Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop, short)
        p.end()


class FingerprintRow(QFrame):
    """One enrolled-finger row in the top list with rename and delete icon."""

    renameRequested = pyqtSignal(str)
    deleteRequested = pyqtSignal(str)

    def __init__(self, finger: str, nickname: str | None, parent=None):
        super().__init__(parent)
        self.finger = finger
        self.setObjectName("fpRow")
        self.setStyleSheet(f"QFrame#fpRow {{ background: {CARD2}; border: 1px solid {BORDER}; border-radius: 9px; }}"
                           f" QLabel {{ background: transparent; border: none; }}")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 6, 8, 6)
        lay.setSpacing(8)
        dot = QLabel("●")
        dot.setStyleSheet(f"color: {AMBER}; font-size: 13px;")
        lay.addWidget(dot)
        title = QLabel(nickname or finger_label(finger))
        title.setStyleSheet(f"color: {TEXT}; font-weight: 700; font-size: 13px;")
        lay.addWidget(title)
        sub = QLabel(f"({finger_label(finger)} · {finger})" if nickname else f"({finger})")
        sub.setStyleSheet(f"color: {MUTED}; font-size: 11px;")
        lay.addWidget(sub, 1)
        self.btn_rename = QPushButton("Rename")
        self.btn_rename.setToolTip(f"Set or clear a nickname for {finger_label(finger)}")
        self.btn_rename.setStyleSheet(
            f"QPushButton {{ background: #14213a; border: 1px solid {BORDER}; border-radius: 6px;"
            f" padding: 4px 9px; color: {TEXT}; font-size: 11px; font-weight: 600; }}"
            f" QPushButton:hover {{ border-color: {ACCENT}; }}")
        self.btn_rename.clicked.connect(lambda: self.renameRequested.emit(self.finger))
        lay.addWidget(self.btn_rename)
        self.btn_delete = QToolButton()
        self.btn_delete.setObjectName("deleteIcon")
        self.btn_delete.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_TrashIcon))
        self.btn_delete.setIconSize(QSize(17, 17))
        self.btn_delete.setFixedSize(30, 28)
        self.btn_delete.setToolTip(f"Remove {finger_label(finger)} fingerprint")
        self.btn_delete.setStyleSheet(
            f"QToolButton#deleteIcon {{ background: #2b1118; border: 1px solid #7f1d1d; border-radius: 6px; padding: 3px; }}"
            f" QToolButton#deleteIcon:hover {{ border-color: {RED}; background: #3a1720; }}")
        self.btn_delete.clicked.connect(lambda: self.deleteRequested.emit(self.finger))
        lay.addWidget(self.btn_delete)


class FingerprintEnrollWizard(QDialog):
    """Print Scan manager: 10-finger hand, enrolled list with nicknames/deletes, login logs."""

    FINGERS = FINGER_ORDER

    def __init__(self, parent, user: str, finger: str = "right-index-finger"):
        super().__init__(parent)
        self.user = user
        self.finger = finger if finger in FINGER_LABELS else "right-index-finger"
        self.selected_finger: str | None = self.finger
        self.proc: QProcess | None = None
        self.del_proc: QProcess | None = None
        self.service_proc: QProcess | None = None
        self.buf = ""
        self.stages = 0
        self._finger_proc: str | None = None  # "enroll" | "delete" | "preparing" | None
        self._busy = False
        self._fingers: list[str] = []
        self._nicknames: dict[str, str] = {}
        self.setWindowTitle("Print Scan Manager — UNIV SECURITY")
        self.resize(1080, 900)
        self.setStyleSheet(
            f"QDialog {{ background: {BG}; color: {TEXT}; }}"
            f" QLabel {{ color: {TEXT}; }}"
            f" QPushButton {{ background: {CARD2}; border: 1px solid {BORDER}; border-radius: 9px;"
            f" padding: 8px 13px; color: {TEXT}; font-weight: 600; }}"
            f" QPushButton:hover {{ border-color: {ACCENT}; background: #172749; }}"
            f" QPushButton#primary {{ background: #b45309; border-color: {AMBER}; color: white; }}"
            f" QPushButton#primary:hover {{ background: #d97706; }}"
            f" QPushButton:disabled {{ color: #5b667c; border-color: #1f2a42; background: #0d1527; }}"
            f" QProgressBar {{ background: {CARD2}; border: 1px solid {BORDER}; border-radius: 8px;"
            f" text-align: center; color: {TEXT}; height: 18px; }}"
            f" QProgressBar::chunk {{ background: {AMBER}; border-radius: 7px; }}"
            f" QScrollArea {{ background: transparent; border: 1px solid {BORDER}; border-radius: 10px; }}"
            f" QScrollArea > QWidget > QWidget {{ background: transparent; }}"
            f" QPlainTextEdit {{ background: #060b17; border: 1px solid {BORDER}; border-radius: 10px;"
            f" color: #a9bddb; font-family: monospace; font-size: 11px; padding: 6px; }}"
        )
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(9)

        hdr = QLabel("Print Scan Manager — 10-Finger Hand")
        hdr.setStyleSheet(f"font-size: 20px; font-weight: 800; color: {TEXT};")
        root.addWidget(hdr)
        sub = QLabel("Green + on a finger = ready to enroll · Amber ↻ = enrolled (click to redo). "
                     "Enrolled fingers appear above with rename and delete controls.")
        sub.setWordWrap(True)
        sub.setStyleSheet(f"color: {MUTED}; font-size: 12px;")
        root.addWidget(sub)

        top_row = QHBoxLayout()
        top_title = QLabel("Enrolled fingerprints")
        top_title.setStyleSheet(f"font-size: 14px; font-weight: 700; color: {TEXT};")
        top_row.addWidget(top_title)
        self.enrolled_label = QLabel("Loading…")
        self.enrolled_label.setStyleSheet(f"color: {MUTED}; font-size: 12px;")
        top_row.addWidget(self.enrolled_label, 1)
        self.btn_refresh = QPushButton("Refresh")
        self.btn_refresh.setToolTip("Refresh enrolled fingerprints and reader state")
        self.btn_refresh.setStyleSheet(
            f"QPushButton {{ background: #14213a; border: 1px solid {BORDER}; border-radius: 6px;"
            f" padding: 4px 9px; color: {TEXT}; font-size: 11px; font-weight: 600; }}")
        self.btn_refresh.clicked.connect(lambda: self._refresh())
        top_row.addWidget(self.btn_refresh)
        root.addLayout(top_row)

        self.enrolled_scroll = QScrollArea()
        self.enrolled_scroll.setWidgetResizable(True)
        self.enrolled_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.enrolled_scroll.setMinimumHeight(58)
        self.enrolled_scroll.setMaximumHeight(146)
        self.enrolled_scroll.setStyleSheet(
            f"QScrollArea {{ background: #070d1c; border: 1px solid {BORDER}; border-radius: 10px; }}")
        self.enrolled_container = QWidget()
        self.enrolled_container.setStyleSheet("background: transparent;")
        self.enrolled_layout = QVBoxLayout(self.enrolled_container)
        self.enrolled_layout.setContentsMargins(8, 7, 8, 7)
        self.enrolled_layout.setSpacing(6)
        self.enrolled_scroll.setWidget(self.enrolled_container)
        root.addWidget(self.enrolled_scroll)

        body = QHBoxLayout()
        body.setSpacing(14)
        self.hand = FingerprintHandWidget()
        self.hand.setMinimumSize(600, 345)
        self.hand.fingerClicked.connect(self._on_hand_clicked)
        body.addWidget(self.hand, 1)

        side = QVBoxLayout()
        side.setSpacing(8)
        self.fp = FingerprintWidget()
        self.fp.setFixedSize(260, 270)
        side.addWidget(self.fp, 0, Qt.AlignmentFlag.AlignHCenter)
        self.step_label = QLabel("Loading fingerprint reader…")
        self.step_label.setWordWrap(True)
        self.step_label.setStyleSheet("font-size: 14px; font-weight: 700;")
        side.addWidget(self.step_label)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        side.addWidget(self.progress)
        self.detail = QLabel("")
        self.detail.setWordWrap(True)
        self.detail.setStyleSheet(f"color: {MUTED}; font-size: 12px;")
        side.addWidget(self.detail)
        tip = QLabel("16 firm touches per finger: cover the sensor, lift fully between touches. "
                     "If KDE asks for your password (polkit), approve it once to allow enrollment/deletion.")
        tip.setWordWrap(True)
        tip.setStyleSheet(f"color: {MUTED}; font-size: 11px;")
        side.addWidget(tip)
        side.addStretch(1)
        body.addLayout(side, 0)
        root.addLayout(body)

        btn_row = QHBoxLayout()
        self.btn_main = QPushButton("Enroll Suggested Finger")
        self.btn_main.setObjectName("primary")
        self.btn_restart = QPushButton("Restart Reader")
        self.btn_restart.setToolTip("Restart fprintd if the Goodix sensor stops responding")
        self.btn_close = QPushButton("Close")
        btn_row.addWidget(self.btn_main)
        btn_row.addWidget(self.btn_restart)
        btn_row.addStretch(1)
        btn_row.addWidget(self.btn_close)
        root.addLayout(btn_row)

        log_hdr = QHBoxLayout()
        log_title = QLabel("Fingerprint login logs")
        log_title.setStyleSheet(f"font-size: 14px; font-weight: 700; color: {TEXT};")
        log_hdr.addWidget(log_title)
        self.log_summary = QLabel("journalctl · current boot")
        self.log_summary.setStyleSheet(f"color: {MUTED}; font-size: 11px;")
        log_hdr.addWidget(self.log_summary, 1)
        self.btn_logs_refresh = QPushButton("Refresh Logs")
        self.btn_logs_refresh.setStyleSheet(
            f"QPushButton {{ background: #14213a; border: 1px solid {BORDER}; border-radius: 6px;"
            f" padding: 4px 9px; color: {TEXT}; font-size: 11px; font-weight: 600; }}")
        self.btn_logs_refresh.clicked.connect(self._refresh_logs)
        log_hdr.addWidget(self.btn_logs_refresh)
        root.addLayout(log_hdr)

        self.logs = QPlainTextEdit()
        self.logs.setReadOnly(True)
        self.logs.setMinimumHeight(140)
        self.logs.setMaximumHeight(190)
        self.logs.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.logs.setPlainText("Loading fingerprint login logs…")
        root.addWidget(self.logs)

        self.btn_main.clicked.connect(self._start_suggested)
        self.btn_restart.clicked.connect(self._restart_reader)
        self.btn_close.clicked.connect(self.reject)
        QTimer.singleShot(100, self._refresh)
        QTimer.singleShot(180, self._refresh_logs)

    # -- refresh / rows ---------------------------------------------------
    def _clear_rows(self) -> None:
        while self.enrolled_layout.count():
            item = self.enrolled_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

    def _refresh(self, keep_widget: bool = False) -> None:
        fingers = enrolled_fingers(self.user)
        self._fingers = list(fingers)
        all_nicks = load_nicknames()
        self._nicknames = {f: all_nicks[f] for f in fingers if f in all_nicks}
        self._clear_rows()
        if fingers:
            for f in fingers:
                row = FingerprintRow(f, self._nicknames.get(f))
                row.renameRequested.connect(self._rename_finger)
                row.deleteRequested.connect(self._delete_finger)
                self.enrolled_layout.addWidget(row)
            self.enrolled_label.setText(f"{len(fingers)} of 10 fingers enrolled")
        else:
            empty = QLabel("No fingerprints enrolled yet — click a green + finger below to enroll.")
            empty.setStyleSheet(f"color: {MUTED}; font-size: 12px; padding: 8px;")
            self.enrolled_layout.addWidget(empty)
            self.enrolled_label.setText("0 of 10 fingers enrolled")
        self.enrolled_layout.addStretch(1)
        self.hand.set_state(fingers, self._nicknames)
        self.hand.set_selected(self.selected_finger)
        self._update_main_button()
        if not keep_widget and self._finger_proc is None:
            self.fp.set_state("idle")
            self.progress.setValue(0)
            if fingers:
                self.step_label.setText("Click an amber ↻ finger to redo its samples, or a green + finger to enroll another.")
                self.detail.setText("Tip: enrolling a second finger lets the Goodix reader build full cross-finger "
                                    "calibration, improving accuracy for all enrolled fingers.")
            else:
                self.step_label.setText("Touch a green + finger on either hand to enroll your first fingerprint.")
                self.detail.setText("All 10 fingers are supported. You will be asked for 16 firm touches.")
        self._set_busy(self._finger_proc is not None)

    def _update_main_button(self) -> None:
        if self._finger_proc is not None:
            self.btn_main.setEnabled(False)
            return
        suggested = self.selected_finger
        if suggested not in FINGER_LABELS:
            unenrolled = [f for f in FINGER_ORDER if f not in self._fingers]
            suggested = unenrolled[0] if unenrolled else (FINGER_ORDER[0] if FINGER_ORDER else None)
        if suggested:
            verb = "Redo" if suggested in self._fingers else "Enroll"
            self.btn_main.setText(f"{verb} {finger_label(suggested)}")
        self.btn_main.setEnabled(bool(suggested))

    def _set_busy(self, busy: bool) -> None:
        self._busy = bool(busy)
        self.hand.setEnabled(not busy)
        self.enrolled_container.setEnabled(not busy)
        self.btn_refresh.setEnabled(not busy)
        self.btn_restart.setEnabled(not busy)
        self._update_main_button()

    def _on_hand_clicked(self, finger: str) -> None:
        if self._busy or self._finger_proc is not None:
            return
        self.selected_finger = finger
        self.hand.set_selected(finger)
        self._update_main_button()
        if finger in self._fingers:
            label = finger_label(finger)
            nick = self._nicknames.get(finger)
            title = f"{label} ({nick})" if nick else label
            if QMessageBox.question(
                    self, "Redo fingerprint",
                    f"Redo {title}?\n\nThe existing samples for this finger will be deleted first, "
                    "then you will touch the sensor 16 times to record new samples.") != QMessageBox.StandardButton.Yes:
                return
            self._start_enroll(finger, replace=True)
        else:
            self._start_enroll(finger, replace=False)

    def _start_suggested(self) -> None:
        if self._busy or self._finger_proc is not None:
            return
        suggested = self.selected_finger
        if suggested not in FINGER_LABELS or (suggested in self._fingers and
                                              all(f in self._fingers for f in FINGER_ORDER)):
            unenrolled = [f for f in FINGER_ORDER if f not in self._fingers]
            suggested = unenrolled[0] if unenrolled else FINGER_ORDER[0]
        self._on_hand_clicked(suggested)

    # -- rename / delete --------------------------------------------------
    def _rename_finger(self, finger: str) -> None:
        if self._busy:
            return
        current = load_nicknames().get(finger, "")
        text, ok = QInputDialog.getText(
            self, "Rename fingerprint",
            f"Nickname for {finger_label(finger)}\n(leave empty to clear):",
            QLineEdit.EchoMode.Normal, current)
        if not ok:
            return
        self._nicknames = set_nickname(finger, text)
        self.selected_finger = finger
        self._refresh(keep_widget=True)
        self.step_label.setText(f"Nickname saved for {finger_label(finger)}.")
        self.detail.setText("")

    def _delete_finger(self, finger: str) -> None:
        if self._busy or self._finger_proc is not None:
            return
        label = finger_label(finger)
        nick = self._nicknames.get(finger)
        title = f"{label} ({nick})" if nick else label
        if QMessageBox.question(
                self, "Remove fingerprint",
                f"Remove {title} from your account?\n\nYou can enroll it again later with a green + finger.") != QMessageBox.StandardButton.Yes:
            return
        self._finger_proc = "delete"
        self._set_busy(True)
        self.fp.set_state("scanning")
        self.progress.setValue(0)
        self.step_label.setText(f"Removing {title}…")
        self.detail.setText("Approve the KDE password prompt (polkit) if it appears.")
        proc = QProcess(self)
        self.del_proc = proc
        proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        proc.finished.connect(lambda code, status, f=finger: self._on_delete_finished(code, status, f))
        proc.start("fprintd-delete", ["-f", finger, self.user])
        QTimer.singleShot(60000, lambda p=proc: p.kill() if p.state() != QProcess.ProcessState.NotRunning else None)

    def _on_delete_finished(self, code: int, _status, finger: str) -> None:
        out = ""
        if self.del_proc is not None:
            out = bytes(self.del_proc.readAllStandardOutput()).decode(errors="replace").strip()
            self.del_proc = None
        self._finger_proc = None
        self._set_busy(False)
        label = finger_label(finger)
        if code == 0:
            remove_nickname(finger)
            self.fp.set_state("idle")
            self.step_label.setText(f"{label} removed ✓")
            self.detail.setText("Fingerprint removed. Click a green + finger to enroll a replacement.")
        else:
            self.fp.set_state("error")
            hint = ""
            if any(w in out.lower() for w in ("not authorized", "permission", "denied", "authentication")):
                hint = " The KDE password prompt was cancelled or denied."
            self.step_label.setText(f"Could not remove {label}.")
            self.detail.setText((out[-180:] if out else "") + hint)
        self._refresh(keep_widget=True)
        self.refresh_parent()
        self._refresh_logs()

    # -- enrollment (delete first when redoing an enrolled finger) --------
    def _start_enroll(self, finger: str, replace: bool = False) -> None:
        if self._busy or self._finger_proc is not None:
            return
        if finger not in FINGER_LABELS:
            return
        self.finger = finger
        self.selected_finger = finger
        self.hand.set_selected(finger)
        self.buf = ""
        self.stages = 0
        self.progress.setValue(0)
        self.detail.setText("Approve the KDE password prompt (polkit) if it appears.")
        self.fp.set_state("scanning")
        self._finger_proc = "preparing"
        self._set_busy(True)
        if replace or finger in self._fingers:
            self.step_label.setText(f"Removing old samples for {finger_label(finger)}…")
            proc = QProcess(self)
            self.del_proc = proc
            proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
            proc.finished.connect(lambda code, status, f=finger: self._after_redo_delete(code, status, f))
            proc.start("fprintd-delete", ["-f", finger, self.user])
            QTimer.singleShot(60000, lambda p=proc: p.kill() if p.state() != QProcess.ProcessState.NotRunning else None)
        else:
            self._launch_enroll_process(finger)

    def _after_redo_delete(self, code: int, _status, finger: str) -> None:
        out = ""
        if self.del_proc is not None:
            out = bytes(self.del_proc.readAllStandardOutput()).decode(errors="replace").strip()
            self.del_proc = None
        if code != 0:
            self._finger_proc = None
            self._set_busy(False)
            self.fp.set_state("error")
            self.step_label.setText(f"Could not remove old samples for {finger_label(finger)}.")
            hint = ""
            if any(w in out.lower() for w in ("not authorized", "permission", "denied", "authentication")):
                hint = " Approve the KDE password prompt (polkit) and try again."
            self.detail.setText((out[-160:] if out else "") + hint)
            self._refresh(keep_widget=True)
            return
        self._launch_enroll_process(finger)

    def _launch_enroll_process(self, finger: str) -> None:
        self.buf = ""
        self.stages = 0
        self.progress.setValue(0)
        self.step_label.setText(f"Touch sensor with {finger_label(finger)}: 1/16 captures. Lift fully between touches…")
        self.detail.setText("Approve the KDE password prompt (polkit) if it appears; then touch the power-button sensor.")
        self.fp.set_state("scanning")
        self._finger_proc = "enroll"
        self._set_busy(True)
        proc = QProcess(self)
        self.proc = proc
        proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        proc.readyReadStandardOutput.connect(self._on_output)
        proc.finished.connect(self._on_enroll_finished)
        proc.start("fprintd-enroll", ["-f", finger, self.user])
        QTimer.singleShot(180000, lambda p=proc: p.kill() if p.state() != QProcess.ProcessState.NotRunning else None)

    def _on_output(self) -> None:
        if self.proc is None:
            return
        data = bytes(self.proc.readAllStandardOutput()).decode(errors="replace")
        self.buf += data
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            self._handle_line(line.strip())

    def _handle_line(self, line: str) -> None:
        if not line or self._finger_proc != "enroll":
            return
        low = line.lower()
        if "enroll-stage-passed" in low or "stage-passed" in low:
            self.stages += 1
            self.progress.setValue(min(96, int(round(self.stages * 100.0 / 16.0))))
            if self.stages >= 16:
                self.step_label.setText("All 16 captures recorded ✓ — finalizing fingerprint…")
            else:
                self.step_label.setText(f"Capture {self.stages}/16 recorded ✓ — lift fully, then touch again…")
            self.detail.setText("Good capture. Keep moving your touch slightly across the sensor.")
            self.fp.set_state("scanning")
        elif "enroll-retry-scan" in low or "stage-failed" in low or "retry-scan" in low or "not match" in low:
            self.step_label.setText(f"Capture {min(self.stages + 1, 16)}/16: touch not clear — press firmly and lift fully.")
            self.detail.setText("Cover the sensor with the pad of your finger; lift completely between touches.")
        elif "enroll-completed" in low:
            self.progress.setValue(100)
            self.step_label.setText("Enrollment complete ✓ — saving encrypted template…")
        elif "already enrolled" in low:
            self.detail.setText(line)
        elif any(w in low for w in ("not authorized", "permission", "denied", "authentication")):
            self.detail.setText("Authorization denied. Approve the KDE password prompt (polkit) to allow fingerprint changes.")

    def _on_enroll_finished(self, code: int, _status) -> None:
        if self.buf.strip():
            self._handle_line(self.buf.strip())
            self.buf = ""
        if self.proc is not None:
            tail = bytes(self.proc.readAllStandardOutput()).decode(errors="replace").strip()
            if tail:
                for extra in tail.splitlines():
                    self._handle_line(extra.strip())
            self.proc = None
        self._finger_proc = None
        self._set_busy(False)
        finger = self.finger
        if code == 0:
            self.fp.set_state("success")
            self.progress.setValue(100)
            self.step_label.setText(f"{finger_label(finger)} enrolled ✓")
            other = [f for f in self._fingers if f != finger]
            if other:
                self.detail.setText("Encrypted fingerprint template saved. Click another green + finger or close.")
            else:
                self.detail.setText("Encrypted template saved. Tip: also enroll a second finger (green +) so the "
                                    "Goodix reader builds cross-finger calibration, improving match accuracy.")
            self.selected_finger = finger
            self.refresh_parent()
        else:
            self.fp.set_state("error")
            detail = self.detail.text()
            hint = ""
            if "not authorized" in detail.lower() or "denied" in detail.lower() or "permission" in detail.lower():
                hint = " Permission denied — approve the KDE password prompt and try again."
            self.step_label.setText("Enrollment did not complete." + hint)
        self._refresh(keep_widget=True)
        self._refresh_logs()

    # -- reader restart & logs -------------------------------------------
    def _restart_reader(self) -> None:
        if self._busy or self._finger_proc is not None:
            return
        if self.service_proc is not None and self.service_proc.state() != QProcess.ProcessState.NotRunning:
            return
        exe = shutil.which("pkexec")
        args = ["systemctl", "restart", "fprintd.service"]
        if exe:
            cmd, qargs = exe, args
        else:
            cmd, qargs = shutil.which("systemctl") or "systemctl", args
        self.detail.setText("Restarting the fingerprint reader service… approve the KDE password prompt if shown.")
        self.step_label.setText("Restarting fingerprint reader…")
        proc = QProcess(self)
        self.service_proc = proc
        proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        def done(code, _status):
            out = bytes(proc.readAllStandardOutput()).decode(errors="replace").strip()
            self.service_proc = None
            if code == 0:
                self.step_label.setText("Fingerprint reader restarted ✓")
                self.detail.setText("Reader service restarted. Click Refresh or enroll/redo a finger.")
            else:
                self.step_label.setText("Could not restart fingerprint reader.")
                self.detail.setText((out[-180:] if out else "Service restart was cancelled or denied."))
            self._refresh(keep_widget=True)
        proc.finished.connect(done)
        proc.start(cmd, qargs)
        QTimer.singleShot(30000, lambda p=proc: p.kill() if p.state() != QProcess.ProcessState.NotRunning else None)

    def _refresh_logs(self) -> None:
        try:
            lines = fingerprint_logs(limit=400)
        except Exception as exc:
            lines = [f"Could not read fingerprint logs: {exc}"]
        self.logs.setPlainText("\n".join(lines))
        bar = self.logs.verticalScrollBar()
        bar.setValue(bar.maximum())
        self.log_summary.setText(f"journalctl · current boot · {len(lines)} matching line(s)")

    def refresh_parent(self) -> None:
        p = self.parent()
        if p is not None and hasattr(p, "refresh_fp_status"):
            try:
                p.refresh_fp_status()
            except Exception:
                pass

    def reject(self) -> None:
        for proc in (self.proc, self.del_proc, self.service_proc):
            if proc is not None and proc.state() != QProcess.ProcessState.NotRunning:
                try:
                    proc.kill()
                except Exception:
                    pass
        super().reject()


def _run_capture(cmd: list[str], timeout: float = 10.0) -> tuple[int, str]:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout + r.stderr).strip()
    except FileNotFoundError:
        return 127, "command not found"
    except subprocess.TimeoutExpired:
        return 124, "timed out"


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.user = getpass.getuser()
        self.setWindowTitle(f"{APP_NAME} — Biometric Login")
        self.resize(1000, 720)
        self.setStyleSheet(f"""
            QMainWindow, QWidget {{ background: {BG}; color: {TEXT}; font-size: 13px; }}
            QFrame#card {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 14px; }}
            QLabel#title {{ font-size: 26px; font-weight: 800; color: {TEXT}; }}
            QLabel#subtitle {{ color: {MUTED}; font-size: 12px; }}
            QLabel#h2 {{ font-size: 16px; font-weight: 700; color: {TEXT}; }}
            QLabel#muted {{ color: {MUTED}; }}
            QLabel#pill {{ background: {CARD2}; border: 1px solid {BORDER}; border-radius: 10px;
                          padding: 5px 12px; color: {MUTED}; }}
            QPushButton {{ background: {CARD2}; border: 1px solid {BORDER}; border-radius: 10px;
                          padding: 10px 14px; color: {TEXT}; font-weight: 600; }}
            QPushButton:hover {{ border-color: {ACCENT}; background: #172749; }}
            QPushButton:disabled {{ color: #5b6b86; border-color: #18233a; }}
            QPushButton#primary {{ background: #0e7490; border-color: {ACCENT}; color: white; }}
            QPushButton#primary:hover {{ background: #0891b2; }}
            QPushButton#danger {{ border-color: #7f1d1d; color: #fca5a5; }}
            QTabWidget::pane {{ border: 1px solid {BORDER}; border-radius: 14px; top: -1px; background: {CARD}; }}
            QTabBar::tab {{ background: transparent; color: {MUTED}; padding: 10px 22px; font-weight: 600; }}
            QTabBar::tab:selected {{ color: {ACCENT}; border-bottom: 2px solid {ACCENT}; }}
            QPlainTextEdit {{ background: #070d1c; border: 1px solid {BORDER}; border-radius: 10px;
                             color: {MUTED}; }}
            QCheckBox {{ color: {TEXT}; spacing: 8px; }}
        """)
        self.workers: list[RequestWorker] = []
        self.fp_proc: QProcess | None = None
        self._build_ui()
        self.refresh_all()
        if os.environ.get("UNIV_GUI_SELFTEST"):
            QTimer.singleShot(900, self.close)

    # -- UI ---------------------------------------------------------------
    def _build_ui(self) -> None:
        root = QWidget()
        lay = QVBoxLayout(root)
        lay.setContentsMargins(24, 20, 24, 20)
        lay.setSpacing(14)

        header = QHBoxLayout()
        title_box = QVBoxLayout()
        title = QLabel(APP_NAME); title.setObjectName("title")
        sub = QLabel("Facial Scan  •  Print Scan  •  On-device  •  No network")
        sub.setObjectName("subtitle")
        title_box.addWidget(title); title_box.addWidget(sub)
        header.addLayout(title_box); header.addStretch(1)
        self.daemon_pill = QLabel("daemon: checking…"); self.daemon_pill.setObjectName("pill")
        self.user_pill = QLabel(f"user: {self.user}"); self.user_pill.setObjectName("pill")
        header.addWidget(self.daemon_pill); header.addWidget(self.user_pill)
        lay.addLayout(header)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_face_tab(), "Facial Scan")
        self.tabs.addTab(self._build_print_tab(), "Print Scan")
        self.tabs.addTab(self._build_security_tab(), "Security")
        lay.addWidget(self.tabs, 1)
        self.setCentralWidget(root)

    def _build_face_tab(self) -> QWidget:
        page = QWidget()
        row = QHBoxLayout(page)
        row.setContentsMargins(18, 18, 18, 18)
        row.setSpacing(18)
        self.face_widget = FaceMeshWidget()
        row.addWidget(self.face_widget, 0)

        right = QVBoxLayout()
        right.setSpacing(10)
        h = QLabel("Facial Scan"); h.setObjectName("h2"); right.addWidget(h)
        self.face_status = QLabel("Checking enrollment…"); self.face_status.setObjectName("muted")
        self.face_status.setWordWrap(True); right.addWidget(self.face_status)
        self.face_msg = QLabel(""); self.face_msg.setWordWrap(True); right.addWidget(self.face_msg)

        # ---- unlock behaviour / settings ---------------------------------
        opts = QHBoxLayout(); opts.setSpacing(10)
        self.face_enable_check = QCheckBox("Enable Facial Scan on lock screen")
        self.unlock_mode_combo = QComboBox()
        self.unlock_mode_combo.addItem("Unlock immediately after face match", 0)
        self.unlock_mode_combo.addItem("Show verified for 1.0 s, then unlock", 1000)
        self.unlock_mode_combo.addItem("Show verified for 1.5 s, then unlock", 1500)
        opts.addWidget(self.face_enable_check); opts.addWidget(self.unlock_mode_combo, 1)
        right.addLayout(opts)
        self.face_enable_check.toggled.connect(self._save_face_policy)
        self.unlock_mode_combo.currentIndexChanged.connect(self._save_face_policy)
        self._policy_loading = False

        grid = QGridLayout(); grid.setSpacing(10)
        self.btn_face_setup = QPushButton("Set Up Facial Scan")
        self.btn_face_setup.setObjectName("primary")
        self.btn_face_test = QPushButton("Test Facial Scan")
        self.btn_face_delete = QPushButton("Remove Facial Scan")
        self.btn_face_delete.setObjectName("danger")
        grid.addWidget(self.btn_face_setup, 0, 0, 1, 2)
        grid.addWidget(self.btn_face_test, 1, 0, 1, 2)
        grid.addWidget(self.btn_face_delete, 2, 0, 1, 2)
        right.addLayout(grid)

        info = QLabel(
            "One face per account. Set Up replaces your Facial Scan templates with a fresh capture; "
            "glasses, mask, aging, low-light and glare variants are simulated in the background automatically. "
            "Templates are numbers only — no photos are ever stored. "
            "On every scan the backlight is raised only for the capture and restored immediately."
        )
        info.setObjectName("muted"); info.setWordWrap(True); right.addWidget(info)
        self.face_paths = QLabel(""); self.face_paths.setObjectName("muted")
        self.face_paths.setWordWrap(True); right.addWidget(self.face_paths)
        right.addStretch(1)
        row.addLayout(right, 1)

        self.btn_face_setup.clicked.connect(lambda: self.open_face_wizard("plain", False))
        self.btn_face_test.clicked.connect(self.face_verify)
        self.btn_face_delete.clicked.connect(self.face_delete)
        return page

    def open_face_wizard(self, condition: str, append: bool) -> None:
        wiz = FaceEnrollWizard(self, self.user, condition=condition, append=append)
        wiz.exec()
        self.face_widget.set_state("idle")
        self.refresh_face_status()

    def open_fp_wizard(self) -> None:
        wiz = FingerprintEnrollWizard(self, self.user)
        wiz.exec()
        self.fp_widget.set_state("idle")
        self.refresh_fp_status()

    def _build_print_tab(self) -> QWidget:
        page = QWidget()
        row = QHBoxLayout(page)
        row.setContentsMargins(18, 18, 18, 18)
        row.setSpacing(18)
        self.fp_widget = FingerprintWidget()
        row.addWidget(self.fp_widget, 0)

        right = QVBoxLayout(); right.setSpacing(10)
        h = QLabel("Print Scan"); h.setObjectName("h2"); right.addWidget(h)
        self.fp_status = QLabel("Checking fingerprint reader…"); self.fp_status.setObjectName("muted")
        self.fp_status.setWordWrap(True); right.addWidget(self.fp_status)
        self.btn_fp_main = QPushButton("Enroll Fingerprint"); self.btn_fp_main.setObjectName("primary")
        b2 = QPushButton("Test Fingerprint")
        b3 = QPushButton("Delete Fingerprints"); b3.setObjectName("danger")
        right.addWidget(self.btn_fp_main); right.addWidget(b2); right.addWidget(b3)
        self.fp_lock_check = QCheckBox("Use fingerprint on the lock screen")
        right.addWidget(self.fp_lock_check)
        self.fp_log = QPlainTextEdit(); self.fp_log.setReadOnly(True)
        self.fp_log.setMaximumHeight(130); self.fp_log.setPlaceholderText("Fingerprint reader output…")
        right.addWidget(self.fp_log)
        note = QLabel("Powered by fprintd + the Goodix 538d community libfprint driver. "
                      "Touch the power-button sensor when prompted and keep touching until enrollment completes.")
        note.setObjectName("muted"); note.setWordWrap(True); right.addWidget(note)
        row.addLayout(right, 1)

        self.btn_fp_main.clicked.connect(self.open_fp_wizard)
        b2.clicked.connect(lambda: self.fp_run(["fprintd-verify", self.user], 30000, "Touch the sensor to verify…"))
        b3.clicked.connect(self.fp_delete)
        self.fp_lock_check.toggled.connect(self.fp_toggle_lock)
        return page

    def _build_security_tab(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page); lay.setContentsMargins(22, 22, 22, 22); lay.setSpacing(12)
        h = QLabel("Security & privacy"); h.setObjectName("h2"); lay.addWidget(h)
        text = QLabel(
            "• Password first: your account password is never modified and always works. "
            "Biometrics are additional options only.\n"
            "• Lock screen (Plasma 6.7.5): Facial Scan runs automatically in the noninteractive kde-smartcard slot "
            "and shows “Facial Scan is scanning…” while active; Print Scan uses KDE's kde-fingerprint slot. "
            "Password unlock is untouched.\n"
            "• Boot login (plasmalogin) is password-only on purpose: biometric prompts before pam_unix block "
            "password input and make login look broken. Facial Scan starts again on the lock screen after login.\n"
            "• A live 468-point 3D face mesh is drawn during setup and checked at unlock when enrolled; "
            "the encrypted mesh + dense texture packet is AES-256-GCM protected under root-only "
            "/var/lib/univ-security. No raw camera frames are saved and nothing leaves your computer.\n"
            "• Setup briefly uses the screen as a colour/dot light stage (~0.7 s) to help dim/coloured "
            "rooms; raw, relit and colour-normalised views are matched and the best verified frame wins.\n"
            "• Adaptive memory only adds a template after a high-confidence, liveness-passed unlock, "
            "with time, novelty and anchor-drift gates.\n"
            "• Honest limits: RGB-only webcam, no IR/depth; Face ID-grade spoof resistance is not possible. "
            "Photo/video replay and look-alikes remain residual risks. Use the password for high-assurance actions."
        )
        text.setWordWrap(True); text.setObjectName("muted"); lay.addWidget(text)
        b = QPushButton("Refresh status"); b.clicked.connect(self.refresh_all)
        lay.addWidget(b, 0, Qt.AlignmentFlag.AlignLeft)
        lay.addStretch(1)
        return page

    # -- generic async request -------------------------------------------
    def _request(self, payload: dict, timeout: float, cb) -> None:
        w = RequestWorker(payload, timeout, self)
        w.result.connect(cb)
        w.finished.connect(lambda: self.workers.remove(w) if w in self.workers else None)
        self.workers.append(w)
        w.start()

    def _set_face_busy(self, busy: bool) -> None:
        for b in (self.btn_face_setup, self.btn_face_test, self.btn_face_delete):
            b.setEnabled(not busy)

    # -- face actions -----------------------------------------------------
    def face_enroll(self, condition: str, append: bool) -> None:
        self._set_face_busy(True)
        self.face_widget.set_state("scanning")
        self.face_msg.setText("Look at the camera — capturing and building templates…")
        payload = {"cmd": "enroll", "user": self.user, "condition": condition,
                   "append": append, "simulate": True, "duration_s": 4.0}
        self._request(payload, 15.0, lambda res: self._face_enroll_done(res, condition))

    def _face_enroll_done(self, res: dict, condition: str) -> None:
        self._set_face_busy(False)
        if res.get("ok"):
            self.face_widget.set_state("success")
            self.face_msg.setText(
                f"Enrolled {res.get('real', 0)} live lighting views + {res.get('simulated', 0)} simulated, "
                f"{res.get('meshes', 0)} encrypted 3D meshes ({condition}). Total anchors: {res.get('anchors', 0)}."
            )
        else:
            self.face_widget.set_state("error")
            self.face_msg.setText(f"{res.get('message', 'Enrollment failed')} {res.get('detail', '')}")
        self.refresh_face_status()

    def face_verify(self) -> None:
        self._set_face_busy(True)
        self.face_widget.set_state("scanning")
        self.face_msg.setText("Looking for your face…")
        self._request({"cmd": "verify", "user": self.user, "timeout_ms": 2500}, 6.0,
                      self._face_verify_done)

    def _face_verify_done(self, res: dict) -> None:
        self._set_face_busy(False)
        if res.get("ok"):
            self.face_widget.set_state("success")
            live = res.get("liveness", {}).get("real")
            self.face_msg.setText(
                f"Verified ✓  score {res.get('score')} · {res.get('mode')} · liveness {live} · "
                f"{res.get('timings_ms', {}).get('total_ms')} ms · memory: {res.get('adaptive')}"
            )
        else:
            self.face_widget.set_state("error")
            self.face_msg.setText(f"{res.get('message', 'Not verified')} {res.get('detail', '')}")
        self.refresh_face_status()

    def face_delete(self) -> None:
        if QMessageBox.question(self, "Delete Facial Scan",
                                f"Delete all Facial Scan templates for {self.user}?") != QMessageBox.StandardButton.Yes:
            return
        self._request({"cmd": "delete", "user": self.user}, 5.0, self._face_delete_done)

    def _face_delete_done(self, res: dict) -> None:
        self.face_widget.set_state("idle")
        self.face_msg.setText("Facial Scan templates deleted." if res.get("ok") else res.get("message", "Delete failed"))
        self.refresh_face_status()

    def refresh_face_status(self) -> None:
        self._request({"cmd": "user_status", "user": self.user}, 4.0, self._face_status_done)
        self._request({"cmd": "get_policy", "user": self.user}, 4.0, self._face_policy_done)

    def _face_policy_done(self, res: dict) -> None:
        if not res.get("ok"):
            return
        pol = res.get("policy", {})
        self._policy_loading = True
        self.face_enable_check.setChecked(bool(pol.get("face_enabled", True)))
        delay = int(pol.get("unlock_delay_ms", 0) or 0)
        idx = 0
        for i in range(self.unlock_mode_combo.count()):
            if int(self.unlock_mode_combo.itemData(i)) == delay:
                idx = i
                break
        self.unlock_mode_combo.setCurrentIndex(idx)
        self._policy_loading = False

    def _save_face_policy(self, *args) -> None:
        if getattr(self, "_policy_loading", False):
            return
        delay = int(self.unlock_mode_combo.currentData() or 0)
        enabled = self.face_enable_check.isChecked()
        self._request({"cmd": "set_policy", "user": self.user, "face_enabled": enabled,
                       "unlock_delay_ms": delay}, 4.0, self._face_policy_saved)

    def _face_policy_saved(self, res: dict) -> None:
        if res.get("ok"):
            self.face_msg.setText("Facial Scan settings saved.")
        else:
            self.face_msg.setText(res.get("message", "Could not save settings."))

    def _face_status_done(self, res: dict) -> None:
        if not res.get("ok"):
            self.face_status.setText("Facial Scan daemon unavailable — is univ-security running?")
            return
        self.daemon_pill.setText("daemon: online")
        enrolled = bool(res.get("enrolled"))
        self.btn_face_delete.setVisible(enrolled)
        self.btn_face_delete.setEnabled(enrolled)
        self.btn_face_setup.setText("Re-enroll Facial Scan" if enrolled else "Set Up Facial Scan")
        if enrolled:
            conds = res.get("conditions", {})
            # Keep the status line compact: group simulated/lighting variants.
            cond_short = {k: v for k, v in conds.items() if not k.startswith("sim_")}
            ct = ", ".join(f"{k}×{v}" for k, v in sorted(cond_short.items()))
            mesh = res.get("mesh") or {}
            mesh_txt = f"{mesh.get('count', 0)} encrypted 3D meshes" if mesh.get("present") else "no 3D mesh yet"
            geom_txt = "geometry guard on" if res.get("geometry_guard") else "geometry guard OFF"
            self.face_status.setText(
                f"Enrolled ✓  anchors: {res.get('anchors')}  ({ct}; + simulated lighting variants)  ·  "
                f"{mesh_txt}  ·  {geom_txt}  ·  adaptive memory: "
                f"{res.get('adaptive')}/{res.get('max_adaptive')}  ·  threshold {res.get('match_threshold')}  ·  "
                f"liveness ≥ {res.get('liveness_threshold')}"
                + ("" if (mesh.get("present") and res.get("geometry_guard")) else
                   "  — re-enroll to activate the full 3D mesh/geometry guard.")
            )
        else:
            self.face_status.setText("Not enrolled yet — press “Set Up Facial Scan” and look at the camera.")

    # -- fingerprint actions ---------------------------------------------
    def refresh_fp_status(self) -> None:
        rc, out = _run_capture(["fprintd-list", self.user], timeout=10)
        if rc == 124:
            self.fp_status.setText("fprintd did not answer in time.")
        elif "no fingers enrolled" in out.lower() or "no fingers" in out.lower():
            self.fp_status.setText("Reader ready ✓  ·  no fingerprints enrolled for this user yet.")
            self.btn_fp_main.setText("Enroll Fingerprint…")
        elif out:
            lines = [l.strip() for l in out.splitlines() if l.strip()]
            self.fp_status.setText("Reader ready ✓  ·  " + " | ".join(lines[-2:])[:220])
            self.btn_fp_main.setText("Manage Fingerprints…")
        else:
            self.fp_status.setText("fprintd not available (is fprintd installed and running?).")
        # lock-screen checkbox state
        rc2, val = _run_capture(["kreadconfig6", "--file", "kscreenlockerrc",
                                 "--group", "Authenticators", "--key", "Fingerprint"], timeout=4)
        want = val.strip().lower() == "true"
        self.fp_lock_check.blockSignals(True)
        self.fp_lock_check.setChecked(want)
        self.fp_lock_check.blockSignals(False)

    def fp_run(self, cmd: list[str], timeout_ms: int, message: str) -> None:
        if self.fp_proc is not None and self.fp_proc.state() != QProcess.ProcessState.NotRunning:
            self.fp_log.appendPlainText("A fingerprint operation is already running.")
            return
        self.fp_log.appendPlainText(f"$ {' '.join(cmd)}")
        self.fp_widget.set_state("scanning")
        self.fp_status.setText(message)
        proc = QProcess(self)
        self.fp_proc = proc
        proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)

        def on_out():
            data = bytes(proc.readAllStandardOutput()).decode(errors="replace")
            if data.strip():
                self.fp_log.appendPlainText(data.strip())

        def on_finished(code, _status):
            self.fp_log.appendPlainText(f"[exit {code}]")
            self.fp_widget.set_state("success" if code == 0 else "error")
            self.refresh_fp_status()

        proc.readyReadStandardOutput.connect(on_out)
        proc.finished.connect(on_finished)
        proc.start(cmd[0], cmd[1:])
        QTimer.singleShot(timeout_ms, lambda p=proc: p.kill() if p.state() != QProcess.ProcessState.NotRunning else None)

    def fp_delete(self) -> None:
        if QMessageBox.question(self, "Delete Fingerprints",
                                f"Delete all fingerprints enrolled for {self.user}?") != QMessageBox.StandardButton.Yes:
            return
        self.fp_run(["fprintd-delete", self.user], 10000, "Deleting fingerprints…")

    def fp_toggle_lock(self, checked: bool) -> None:
        rc, out = _run_capture(["kwriteconfig6", "--file", "kscreenlockerrc",
                                "--group", "Authenticators", "--key", "Fingerprint",
                                "true" if checked else "false"], timeout=5)
        if rc != 0:
            self.fp_log.appendPlainText(f"Could not update kscreenlockerrc: {out}")

    # -- startup ----------------------------------------------------------
    def refresh_all(self) -> None:
        try:
            pong = request({"cmd": "ping"}, timeout=2.0)
            self.daemon_pill.setText(f"daemon: online v{pong.get('version')}")
        except Exception:
            self.daemon_pill.setText("daemon: offline")
        self.refresh_face_status()
        self.refresh_fp_status()


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    wizard = None
    if "--wizard" in args:
        try:
            wizard = args[args.index("--wizard") + 1]
        except IndexError:
            wizard = None
        args = [a for i, a in enumerate(args) if a != "--wizard" and (i == 0 or args[i - 1] != "--wizard")]
    app = QApplication([sys.argv[0]])
    app.setApplicationName(APP_NAME)
    user = getpass.getuser()
    if wizard == "fingerprint":
        dlg = FingerprintEnrollWizard(None, user)
        dlg.exec()
        return 0
    if wizard in ("face", "glasses", "mask"):
        condition = "plain" if wizard == "face" else wizard
        append = wizard != "face"
        dlg = FaceEnrollWizard(None, user, condition=condition, append=append)
        dlg.exec()
        return 0
    win = MainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
