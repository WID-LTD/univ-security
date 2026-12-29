"""Capture protocol: probe → route (normal / glare / dark) → bounded frame burst."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .platforms import Camera
from .vision import FaceEngine


@dataclass
class CaptureResult:
    frames: list[np.ndarray] = field(default_factory=list)
    mode: str = "normal"
    probe_stats: dict = field(default_factory=dict)
    boost: dict = field(default_factory=dict)
    capture_ms: float = 0.0


def capture_frames(cam: Camera, illum, deadline: float) -> CaptureResult:
    """Probe the scene and capture frames with exposure/illumination strategy."""
    t0 = time.monotonic()
    res = CaptureResult()
    try:
        cam.set_auto()
        # settle auto-exposure
        cam.grab(2, deadline)
        probe_frames = cam.grab(2, deadline)
        if not probe_frames:
            res.mode = "no_frame"
            return res
        probe = probe_frames[-1]
        st = FaceEngine.luma_stats(probe)
        res.probe_stats = st

        if st["center"] < 38.0 or st["p95"] < 70.0:
            res.mode = "dark"
            with illum.boost() as info:
                res.boost = dict(info)
                cam.set_manual(exposure=220, gain=6)
                time.sleep(0.08)
                frames = cam.grab(5, deadline)
                if time.monotonic() < deadline - 0.15:
                    cam.set_manual(exposure=320, gain=8)
                    frames.extend(cam.grab(3, deadline))
                res.frames = frames
        elif st["clipped"] > 0.02 or st["mean"] > 215.0 or st["p95"] >= 252.0:
            res.mode = "glare"
            # Strong-light strategy: gain 1, manual bracket from the sensor minimum
            # (0.9 ms) upward; discard settle frames after each exposure change.
            frames: list[np.ndarray] = []
            for exp in (9, 14, 24, 45, 90):
                if time.monotonic() >= deadline - 0.15:
                    break
                cam.set_manual(exposure=exp, gain=1)
                cam.v4l2_set(brightness=-16, contrast=-8, saturation=0)
                cam.grab(2, deadline)          # let exposure settle
                got = cam.grab(2, deadline)
                if got:
                    frames.extend(got)
            # Gamma-compressed copies of the darkest frames help detection/embedding
            # when highlights are still partly clipped.
            for f in list(frames[:4]):
                gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
                if float((gray >= 248).mean()) > 0.05:
                    g = np.clip(255.0 * np.power(f.astype(np.float32) / 255.0, 1.8), 0, 255).astype(np.uint8)
                    frames.append(g)
            # restore neutral image controls for later attempts
            cam.v4l2_set(brightness=0, contrast=0, saturation=64)
            # clipped probe as a last resort
            frames.append(probe)
            res.frames = frames
        else:
            res.mode = "normal"
            cam.set_manual(exposure=90, gain=2)
            cam.v4l2_set(brightness=0, contrast=0, saturation=64)
            time.sleep(0.02)
            frames = cam.grab(5, deadline)
            if not frames:
                frames = probe_frames
            res.frames = frames
    finally:
        res.capture_ms = (time.monotonic() - t0) * 1000.0
    return res


def enroll_capture(cam: Camera, illum, duration_s: float = 3.0, max_frames: int = 40) -> list[np.ndarray]:
    """Capture a short burst for enrollment using auto exposure (screen boost if dark)."""
    frames: list[np.ndarray] = []
    cam.set_auto()
    cam.grab(3)
    probe = cam.grab(1)
    dark = False
    if probe:
        st = FaceEngine.luma_stats(probe[-1])
        dark = st["center"] < 38.0 or st["p95"] < 70.0
    ctx = illum.boost() if dark else None
    try:
        if ctx is not None:
            ctx.__enter__()
        deadline = time.monotonic() + duration_s
        while time.monotonic() < deadline and len(frames) < max_frames:
            f = cam.read()
            if f is not None:
                frames.append(f)
            time.sleep(0.02)
    finally:
        if ctx is not None:
            try:
                ctx.__exit__(None, None, None)
            except Exception:
                pass
    return frames
