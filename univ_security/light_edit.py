"""Local light editing (dodge & burn) shared by Light Lab and the capture engine.

Each edit point brightens or darkens a feathered elliptical region:
  {"x": 0..1, "y": 0..1, "radius": 0.05..0.8, "strength": -100..100}
Positive strength brightens (recovers dark/shaded areas), negative reduces
(recovers blown highlights/reflections). Gain is exponential in strength:
+100 ≈ 3.5×, +55 ≈ 2×, 0 = unchanged, −55 ≈ 0.5×, −100 ≈ 0.28×.
"""
from __future__ import annotations

import numpy as np


def sanitize_edits(edits) -> list[dict]:
    out = []
    if not isinstance(edits, list):
        return out
    for e in edits[:12]:
        if not isinstance(e, dict):
            continue
        try:
            x = max(0.0, min(1.0, float(e.get("x", 0.5))))
            y = max(0.0, min(1.0, float(e.get("y", 0.5))))
            r = max(0.05, min(0.8, float(e.get("radius", 0.2))))
            s = max(-100.0, min(100.0, float(e.get("strength", 0.0))))
        except (TypeError, ValueError):
            continue
        out.append({"x": x, "y": y, "radius": r, "strength": s})
    return out


def apply_local_edits(frame_bgr: np.ndarray, edits) -> np.ndarray:
    """Apply feathered local exposure points to a BGR uint8 frame."""
    pts = sanitize_edits(edits)
    if not pts or frame_bgr is None:
        return frame_bgr
    h, w = frame_bgr.shape[:2]
    out = frame_bgr.astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    min_dim = float(min(h, w))
    for e in pts:
        s = e["strength"]
        if abs(s) < 1.0:
            continue
        cx, cy = e["x"] * w, e["y"] * h
        r = max(3.0, e["radius"] * min_dim)
        d2 = (xx - cx) ** 2 + (yy - cy) ** 2
        mask = np.exp(-d2 / (2.0 * r * r)).astype(np.float32)
        gain = float(2.0 ** (s / 55.0))
        out *= (1.0 + mask[..., None] * (gain - 1.0))
    return np.clip(out, 0, 255).astype(np.uint8)
