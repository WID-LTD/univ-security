"""Local light editing (dodge & burn) shared by Light Lab and the capture engine.

Each edit point brightens or darkens a feathered elliptical region:
  {"x": 0..1, "y": 0..1, "radius": 0.05..0.8, "strength": -100..100}
Positive strength brightens (recovers dark/shaded areas), negative reduces
(recovers blown highlights/reflections). Gain is exponential in strength:
+100 ≈ 3.5×, +55 ≈ 2×, 0 = unchanged, −55 ≈ 0.5×, −100 ≈ 0.28×.
"""
from __future__ import annotations

import cv2
import numpy as np

_GRID_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}


def _grid(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    key = (h, w)
    if key not in _GRID_CACHE:
        if len(_GRID_CACHE) > 4:
            _GRID_CACHE.clear()
        yy, xx = np.mgrid[0:h, 0:w]
        _GRID_CACHE[key] = (yy.astype(np.float32), xx.astype(np.float32))
    return _GRID_CACHE[key]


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
    yy, xx = _grid(h, w)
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


def gamma_lift(frame_bgr: np.ndarray, gamma: float = 0.55) -> np.ndarray:
    """Brighten shadows to help locate a face/body in a dark or backlit frame."""
    if frame_bgr is None:
        return frame_bgr
    return np.clip(255.0 * np.power(frame_bgr.astype(np.float32) / 255.0, gamma), 0, 255).astype(np.uint8)


def normalize_color_cast(frame_bgr: np.ndarray, strength: float = 0.85):
    """Reduce coloured-light cast on a face crop (BGR, e.g. an aligned 112x112).

    Grey-world in linearised light, restricted to usable face pixels, with gains
    clamped and luminance-preserving. This is deliberately a *soft* correction:
    normal warm skin should not be bleached, while strong blue/green/red screen
    or LED light is pulled back toward neutral. Returns ``(out_bgr, info)``.

    The correction is only applied when the channel ratio is clearly beyond
    normal skin variation; otherwise the input is returned unchanged so raw
    recognition benefits from untouched pixels.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return frame_bgr, {"applied": False, "cast": 1.0}
    src = frame_bgr.astype(np.float32)
    h, w = src.shape[:2]
    # Central region of an aligned crop / face ROI; avoid background corners.
    y0, y1 = int(h * 0.18), max(int(h * 0.82), int(h * 0.18) + 1)
    x0, x1 = int(w * 0.16), max(int(w * 0.84), int(w * 0.16) + 1)
    roi = src[y0:y1, x0:x1]
    gray = cv2.cvtColor(roi.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32) if roi.size else np.zeros(1, np.float32)
    usable = (gray > 18.0) & (gray < 248.0)
    if int(usable.sum()) < 24:
        usable = gray > 8.0
    if int(usable.sum()) < 12:
        return frame_bgr, {"applied": False, "cast": 1.0}
    # Mean linear light per BGR channel over usable face pixels.
    lin = np.power(np.clip(roi / 255.0, 0.0, 1.0), 2.2)
    vals = []
    for c in range(3):
        v = lin[..., c][usable]
        vals.append(float(v.mean()) if v.size else 0.0)
    vals = [max(v, 1e-4) for v in vals]
    ratio = max(vals) / min(vals)
    # Normal skin can already be ~1.5x between blue and red in linear light;
    # only treat a stronger deviation as an illuminant cast.
    if ratio < 1.85:
        return frame_bgr, {"applied": False, "cast": round(float(ratio), 2),
                           "gain_bgr": [1.0, 1.0, 1.0], "strength": 0.0}
    # Target neutral linear channel levels, compensated to preserve Rec.601 luma.
    weights = (0.114, 0.587, 0.299)
    raw_g = [1.0 / v for v in vals]
    denom = sum(w * g for w, g in zip(weights, raw_g)) or 1.0
    gains = np.clip([g / denom for g in raw_g], 0.42, 2.4)
    # Re-normalise after clamping so brightness stays stable.
    luma_gain = sum(w * g for w, g in zip(weights, gains)) or 1.0
    gains = gains / luma_gain
    amt = float(max(0.0, min(0.92, strength * min(1.0, (ratio - 1.55) / 1.8))))
    eff = 1.0 + (gains - 1.0) * amt
    out_lin = lin * eff[None, None, :]
    out_roi = np.clip(np.power(np.clip(out_lin, 0.0, 1.0), 1.0 / 2.2) * 255.0, 0, 255).astype(np.uint8)
    out = frame_bgr.copy()
    out[y0:y1, x0:x1] = out_roi
    info = {"applied": True, "cast": round(float(ratio), 2),
            "gain_bgr": [round(float(g), 3) for g in eff], "strength": round(amt, 2)}
    return out, info


def _smoothstep(x, lo: float, hi: float):
    t = np.clip((x - lo) / max(1e-6, hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def relight_face(frame_bgr: np.ndarray, bbox=None, target_luma: float = 105.0,
                 max_gain: float = 3.2, tame_bg: bool = True):
    """Virtual fill light + background light reduction around a detected face.

    This is the software version of "collect light from the surroundings and
    point it at the face": bright background/window light is rolled off outside
    the face, and the face region is lifted with a feathered elliptical mask.

    bbox = (x, y, w, h) in pixels; if None a centred fallback ellipse is used.
    Returns (edited_bgr_uint8, info_dict).
    """
    if frame_bgr is None:
        return frame_bgr, {"applied": False}
    h, w = frame_bgr.shape[:2]
    if h < 8 or w < 8:
        return frame_bgr, {"applied": False}
    fallback = bbox is None
    core = (0, 0, w, h)
    if bbox is not None:
        x, y, bw, bh = [float(v) for v in bbox]
        cx, cy = x + bw / 2.0, y + bh / 2.0
        rx = max(bw * 0.70, w * 0.10)
        ry = max(bh * 0.78, h * 0.10)
        # Sample the central face (eyes/nose/cheeks), not the bright corners around it.
        core = (max(0, int(x + 0.22 * bw)), max(0, int(y + 0.22 * bh)),
                min(w, int(x + 0.78 * bw)), min(h, int(y + 0.78 * bh)))
    else:
        cx, cy = w * 0.5, h * 0.47
        rx, ry = w * 0.26, h * 0.36
        core = (int(w * 0.38), int(h * 0.32), int(w * 0.62), int(h * 0.62))
    yy, xx = _grid(h, w)
    dx = (xx - cx) / max(1.0, rx)
    dy = (yy - cy) / max(1.0, ry)
    d = dx * dx + dy * dy
    t = (d - 0.55) / 0.70
    np.clip(t, 0.0, 1.0, out=t)
    face_mask = (1.0 - t * t * (3.0 - 2.0 * t)).astype(np.float32)
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    x0, y0, x1, y1 = core
    core_gray = gray[y0:y1, x0:x1]
    if core_gray.size >= 16:
        face_luma = float(core_gray.mean())
    else:
        face_luma = float((gray * face_mask).sum() / (float(face_mask.sum()) + 1e-6))
    bg_mask = 1.0 - face_mask
    bg_luma = float((gray * bg_mask).sum() / (float(bg_mask.sum()) + 1e-6))
    clipped_bg = float(((gray >= 248) & (bg_mask > 0.5)).sum() / (float((bg_mask > 0.5).sum()) + 1e-6))

    out = frame_bgr.astype(np.float32)
    tame_amt = 0.0
    if tame_bg and (bg_luma > face_luma + 30.0 or clipped_bg > 0.015 or (bg_luma > 155.0 and face_luma < 95.0)):
        tame_amt = 0.58 if (bg_luma > face_luma + 65.0 or clipped_bg > 0.03) else 0.42
        hi_w = _smoothstep(gray, max(face_luma + 30.0, 115.0), 242.0)
        bg_weight = (bg_mask * hi_w).astype(np.float32)
        out *= (1.0 - tame_amt * bg_weight[..., None])

    gain = min(max_gain, max(1.0, target_luma / max(face_luma, 12.0)))
    if gain > 1.01:
        protect = 1.0 - 0.60 * _smoothstep(gray, 145.0, 235.0)
        lift = (face_mask * protect).astype(np.float32)
        out *= (1.0 + lift[..., None] * (gain - 1.0))

    out_u8 = np.clip(out, 0, 255).astype(np.uint8)
    out_gray = cv2.cvtColor(out_u8, cv2.COLOR_BGR2GRAY).astype(np.float32)
    out_core = out_gray[y0:y1, x0:x1]
    if out_core.size >= 16:
        after = float(out_core.mean())
    else:
        after = float((out_gray * face_mask).sum() / (float(face_mask.sum()) + 1e-6))
    info = {
        "applied": bool(gain > 1.01 or tame_amt > 0.0),
        "gain": round(float(gain), 2),
        "background_tamed": round(float(tame_amt), 2),
        "face_luma_before": round(face_luma, 1),
        "face_luma_after": round(after, 1),
        "bg_luma": round(bg_luma, 1),
        "fallback": fallback,
    }
    return out_u8, info
