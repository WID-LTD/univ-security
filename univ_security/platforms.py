"""Platform abstraction layer.

Linux is the primary implementation. Windows/macOS/FreeBSD adapters implement the
same interface for the universal build; hardware-specific calls degrade gracefully
when an API is unavailable.
"""
from __future__ import annotations

import glob
import os
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np


def platform_name() -> str:
    if sys.platform.startswith("linux"):
        return "linux"
    if sys.platform.startswith("win"):
        return "windows"
    if sys.platform == "darwin":
        return "macos"
    if "freebsd" in sys.platform:
        return "freebsd"
    return sys.platform


# ---------------------------------------------------------------------------
# Camera discovery / capture
# ---------------------------------------------------------------------------

_CAMERA_CACHE: str | None = None


def _linux_find_camera() -> str | None:
    """Pick the built-in laptop camera quickly from sysfs, never virtual loopback cameras."""
    global _CAMERA_CACHE
    if _CAMERA_CACHE:
        return _CAMERA_CACHE
    override = os.environ.get("UNIV_CAMERA")
    if override:
        _CAMERA_CACHE = override
        return override
    best = None  # (score, dev)
    for name_file in sorted(glob.glob("/sys/class/video4linux/video*/name")):
        try:
            name = Path(name_file).read_text(errors="ignore").strip()
        except OSError:
            continue
        dev = "/dev/" + Path(name_file).parent.name
        if not os.path.exists(dev):
            continue
        low = name.lower()
        if any(skip in low for skip in ("irium", "loopback", "dummy", "metadata", "v4l2loopback")):
            continue
        score = 0
        if "integrated_webcam" in low or "integrated webcam" in low:
            score += 100
        if "uvc" in low or "camera" in low or "webcam" in low:
            score += 10
        if score and (best is None or score > best[0]):
            best = (score, dev)
    _CAMERA_CACHE = best[1] if best else "/dev/video1"
    return _CAMERA_CACHE


def find_camera() -> str | None:
    p = platform_name()
    if p == "linux":
        return _linux_find_camera()
    if p in ("windows", "macos", "freebsd"):
        return os.environ.get("UNIV_CAMERA", "0")
    return os.environ.get("UNIV_CAMERA", "0")


class Camera:
    """Camera wrapper with V4L2 manual controls on Linux."""

    def __init__(self, device: str | None = None, width: int = 640, height: int = 480, fps: int = 30):
        self.device = device or find_camera()
        self.width, self.height, self.fps = width, height, fps
        self.cap: cv2.VideoCapture | None = None
        self.is_linux = platform_name() == "linux"

    def open(self, timeout_s: float = 1.0) -> None:
        if self.is_linux and self.device and self.device.startswith("/dev/"):
            self.cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
        else:
            try:
                self.cap = cv2.VideoCapture(int(self.device))
            except (TypeError, ValueError):
                self.cap = cv2.VideoCapture(self.device)
        if not self.cap or not self.cap.isOpened():
            raise RuntimeError(f"camera unavailable: {self.device}")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def close(self) -> None:
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None

    def __enter__(self) -> "Camera":
        self.open()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- controls ---------------------------------------------------------
    def v4l2_set(self, **ctrls) -> bool:
        """Set V4L2 controls with v4l2-ctl. Returns True on success."""
        if not self.is_linux:
            return False
        exe = shutil.which("v4l2-ctl") or "/usr/bin/v4l2-ctl"
        if not os.path.exists(exe) or not self.device:
            return False
        arg = ",".join(f"{k}={v}" for k, v in ctrls.items())
        try:
            r = subprocess.run([exe, "-d", self.device, "--set-ctrl", arg],
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=2)
            return r.returncode == 0
        except Exception:
            return False

    def set_auto(self) -> None:
        """Return the camera to neutral auto exposure.

        Always reset the software image controls too: previous manual/auto-tune
        sessions used to leave brightness=-32 / contrast high behind, which made
        every later capture dark even after auto exposure was re-enabled.
        """
        self.v4l2_set(brightness=0, contrast=0, saturation=64)
        self.v4l2_set(auto_exposure=3, gain=1, white_balance_automatic=1)
        self.v4l2_set(backlight_compensation=0)

    def set_manual(self, exposure: int, gain: int = 1) -> None:
        exp = max(9, min(625, int(exposure)))
        g = max(1, min(8, int(gain)))
        self.v4l2_set(auto_exposure=1, exposure_time_absolute=exp, gain=g,
                      backlight_compensation=0, white_balance_automatic=0, white_balance_temperature=4600)

    def read(self) -> np.ndarray | None:
        if self.cap is None:
            return None
        ok, frame = self.cap.read()
        return frame if ok and frame is not None else None

    def grab(self, n: int, deadline: float | None = None) -> list[np.ndarray]:
        frames: list[np.ndarray] = []
        for _ in range(n):
            if deadline is not None and time.monotonic() >= deadline:
                break
            f = self.read()
            if f is not None:
                frames.append(f)
        return frames


# ---------------------------------------------------------------------------
# Display illumination (backlight)
# ---------------------------------------------------------------------------

class LinuxIllumination:
    def __init__(self) -> None:
        self._dir = None
        for d in sorted(glob.glob("/sys/class/backlight/*")):
            if os.access(Path(d) / "brightness", os.W_OK) or os.geteuid() == 0:
                self._dir = d
                break

    def available(self) -> bool:
        return self._dir is not None

    def get(self) -> int | None:
        if not self._dir:
            return None
        try:
            return int(Path(self._dir, "brightness").read_text().strip())
        except Exception:
            return None

    def set(self, value: int) -> bool:
        if not self._dir:
            return False
        try:
            maxb = int(Path(self._dir, "max_brightness").read_text().strip())
            value = max(0, min(maxb, int(value)))
            Path(self._dir, "brightness").write_text(str(value))
            return True
        except Exception:
            return False

    def max_brightness(self) -> int | None:
        if not self._dir:
            return None
        try:
            return int(Path(self._dir, "max_brightness").read_text().strip())
        except Exception:
            return None

    @contextmanager
    def boost(self):
        """Raise brightness to max for the duration of the scan, then restore."""
        old = self.get()
        maxb = self.max_brightness()
        changed = False
        try:
            if old is not None and maxb and old < maxb:
                changed = self.set(maxb)
            yield {"old": old, "max": maxb, "changed": changed}
        finally:
            if changed and old is not None:
                self.set(old)


class NullIllumination:
    def available(self) -> bool:
        return False

    def get(self):
        return None

    def set(self, value: int) -> bool:
        return False

    def max_brightness(self):
        return None

    @contextmanager
    def boost(self):
        yield {"old": None, "max": None, "changed": False}


def get_illumination():
    if platform_name() == "linux":
        return LinuxIllumination()
    # Windows: WMI/Win32 brightness; macOS: DisplayServices — implemented in
    # platform builds. The null provider keeps the core portable.
    return NullIllumination()
