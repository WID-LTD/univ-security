"""Brief full-screen colour/dot illumination overlay for active-light 3D capture.

Used only inside our own visible setup/Test windows (never on the KDE lock
screen). The screen acts as a small programmable light stage: it lights the
face in front of the laptop while the camera captures a short burst, giving
known neutral/colour/shading samples for lighting normalisation.
"""
from __future__ import annotations

from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import QApplication, QWidget

# name, background RGB (0-255), dot colour RGB or None
PATTERNS = [
    ("white", (255, 255, 255), None),
    ("warm", (255, 214, 170), None),
    ("red", (255, 32, 32), None),
    ("green", (32, 255, 48), None),
    ("blue", (32, 48, 255), None),
    ("dots", (4, 6, 12), (255, 255, 255)),
]
PATTERN_MS = 90


class LightStageOverlay(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent, Qt.WindowType.FramelessWindowHint |
                         Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.Tool)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setStyleSheet("background: black;")
        self.pattern = "white"
        self._color = QColor(255, 255, 255)
        self._dot: QColor | None = None

    def start(self) -> None:
        screen = QApplication.primaryScreen()
        if screen is not None:
            self.setGeometry(screen.geometry())
        self.set_pattern("white")
        self.showFullScreen()
        self.raise_()

    def stop(self) -> None:
        try:
            self.hide()
            self.close()
        except Exception:
            pass

    def set_pattern(self, name: str, process: bool = False) -> None:
        for pname, rgb, dot in PATTERNS:
            if pname == name:
                self.pattern = name
                self._color = QColor(*rgb)
                self._dot = QColor(*dot) if dot else None
                break
        self.update()
        if process:
            QApplication.processEvents()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), self._color)
        if self._dot is not None:
            w, h = self.width(), self.height()
            step = 56
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(self._dot)
            for y in range(step // 2, h, step):
                for x in range((y // step % 2) * (step // 2) + step // 2, w, step):
                    p.drawEllipse(x - 5, y - 5, 10, 10)
        p.end()


class LightRingOverlay(QWidget):
    """Bright white circle/ring light around the display edge for dark rooms.

    The centre is transparent and input passes through, so the setup preview,
    guidance and progress remain visible and usable while the ring lights the
    face. Used together with maximum panel backlight in our setup wizard only.
    """

    def __init__(self, parent=None):
        super().__init__(None, Qt.WindowType.FramelessWindowHint |
                         Qt.WindowType.WindowStaysOnTopHint |
                         Qt.WindowType.Tool |
                         Qt.WindowType.WindowTransparentForInput)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setStyleSheet("background: transparent;")
        self.color = QColor(255, 255, 255)

    def start(self, parent=None) -> None:
        screen = None
        try:
            if parent is not None and parent.screen() is not None:
                screen = parent.screen()
        except Exception:
            screen = None
        if screen is None:
            screen = QApplication.primaryScreen()
        if screen is not None:
            self.setGeometry(screen.geometry())
            try:
                handle = self.windowHandle()
                if handle is not None:
                    handle.setScreen(screen)
            except Exception:
                pass
        self.showFullScreen()
        self.raise_()
        self.update()

    def stop(self) -> None:
        try:
            self.hide()
            self.close()
        except Exception:
            pass

    def paintEvent(self, event) -> None:
        w, h = self.width(), self.height()
        if w <= 0 or h <= 0:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
        p.fillRect(self.rect(), QColor(0, 0, 0, 0))
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
        cx, cy = w / 2.0, h / 2.0
        # Thick circular ring hugging the screen, with a soft outer halo.
        thickness = max(34.0, min(w, h) * 0.105)
        radius = max(40.0, min(w, h) * 0.5 - thickness * 0.60)
        p.setBrush(Qt.BrushStyle.NoBrush)
        for alpha, mult in ((34, 1.55), (70, 1.24), (255, 1.0)):
            col = QColor(self.color.red(), self.color.green(), self.color.blue(), alpha)
            pen = QPen(col, thickness * mult)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(pen)
            rr = radius + thickness * (mult - 1.0) * 0.5
            p.drawEllipse(QRectF(cx - rr, cy - rr, rr * 2.0, rr * 2.0))
        p.end()
