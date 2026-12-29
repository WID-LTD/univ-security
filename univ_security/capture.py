"""Capture protocol: probe → route (normal / glare / dark) → bounded frame burst."""
from __future__ import annotations

import json
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .light_edit import apply_local_edits
from .platforms import Camera, IlluminationLease
from .vision import FaceEngine


@dataclass
class CaptureResult:
    frames: list[np.ndarray] = field(default_factory=list)
    mode: str = "normal"
    probe_stats: dict = field(default_factory=dict)
    boost: dict = field(default_factory=dict)
    capture_ms: float = 0.0


def _load_profiles(profiles_path, user: str | None) -> list[dict]:
    if not profiles_path:
        return []
    try:
        data = json.loads(Path(profiles_path).read_text())
        profs = data.get("profiles", []) if isinstance(data, dict) else []
    except Exception:
        return []
    if user:
        own = [p for p in profs if p.get("user") == user]
        if own:
            profs = own
    # Only trust profiles that were captured with a real detected face (old
    # auto-tune steps with face_luma=None poisoned the engine with black frames).
    good = []
    for p in profs:
        if not isinstance(p, dict) or not p.get("exposure"):
            continue
        if p.get("face_luma") is None:
            continue
        if str(p.get("label", "")).startswith("auto-step"):
            continue
        if int(p.get("exposure") or 0) < 9 or int(p.get("gain") or 1) < 1:
            continue
        good.append(p)
    good.sort(key=lambda p: p.get("epoch") or 0.0, reverse=True)
    return good


@contextmanager
def _boost_scope(illum, session):
    """Use a shared scan-long brightness lease when supplied, else a one-shot boost."""
    if session is not None:
        yield session.boost()
    else:
        with illum.boost() as info:
            yield info


def capture_frames(cam: Camera, illum, deadline: float, user: str | None = None,
                   profiles_path=None, boost_session=None) -> CaptureResult:
    """Probe the scene and capture frames with exposure/illumination strategy.

    Tuned scenarios saved from the Light Lab dashboard are automatically used as
    the first exposure candidates for glare/normal/dark lighting.
    """
    t0 = time.monotonic()
    res = CaptureResult()
    profiles = _load_profiles(profiles_path, user)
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

        if st["mean"] < 65.0 or st["p95"] < 72.0:
            res.mode = "dark"
            saved = next((p for p in profiles if p.get("light_class") == "dark"), None)
            edits = saved.get("local_edits") if saved else None
            with _boost_scope(illum, boost_session) as info:
                res.boost = dict(info)
                frames: list[np.ndarray] = []
                if saved:
                    cam.set_manual(exposure=int(saved.get("exposure") or 220), gain=int(saved.get("gain") or 6))
                    cam.v4l2_set(brightness=int(saved.get("brightness") or 0), contrast=int(saved.get("contrast") or 0),
                                 saturation=64, backlight_compensation=0)
                    if time.monotonic() < deadline - 0.08:
                        time.sleep(0.06)
                    frames = cam.grab(4, deadline)
                else:
                    # After raising the panel to max, let auto exposure re-meter:
                    # a jump from minimum to full backlight can either illuminate
                    # the face enough or briefly overexpose while AE adapts.
                    cam.set_auto()
                    cam.grab(2, deadline)
                    settle = cam.grab(2, deadline)
                    if settle:
                        frames.extend(settle)
                    lit_st = FaceEngine.luma_stats(frames[-1]) if frames else {"center": 0.0, "p95": 0.0, "clipped": 0.0}
                    if (lit_st["clipped"] > 0.06 or lit_st["center"] > 200.0 or
                            lit_st["p95"] > 245.0):
                        # Let AE pull down after the panel brightness jump.
                        if time.monotonic() < deadline - 0.12:
                            cam.set_auto()
                            cam.grab(2, deadline)
                            adjusted = cam.grab(2, deadline)
                            if adjusted:
                                frames.extend(adjusted)
                                lit_st = FaceEngine.luma_stats(adjusted[-1])
                    if lit_st["center"] < 68.0 or lit_st["p95"] < 104.0:
                        # Still dark even at full panel brightness: bracket high
                        # exposure/gain manually so the face gets real photons.
                        for exp, gain in ((200, 5), (340, 8), (580, 8)):
                            if time.monotonic() >= deadline - 0.12:
                                break
                            cam.set_manual(exposure=exp, gain=gain)
                            time.sleep(0.04)
                            got = cam.grab(2, deadline)
                            if not got:
                                break
                            frames.extend(got)
                            gst = FaceEngine.luma_stats(got[-1])
                            if gst["center"] > 125.0 and gst["p95"] > 175.0:
                                break
                    elif time.monotonic() < deadline - 0.10:
                        # Properly illuminated after boost: collect a few more auto frames.
                        frames.extend(cam.grab(3, deadline))
                if edits:
                    frames = [apply_local_edits(f, edits) for f in frames]
                res.frames = frames
        elif st["center"] < 90.0 and (st["clipped"] > 0.015 or st["p95"] >= 248.0 or (st["mean"] - st["center"]) > 40.0):
            # Backlit subject: bright window/behind-light makes the face dark.
            # Meter on the centre (the person) instead of the bright background and
            # raise exposure until the face region is usable; the background is
            # allowed to clip.  This is real photons from the face, not invented light.
            res.mode = "backlit"
            saved = next((p for p in profiles if p.get("light_class") == "backlit"), None)
            edits = saved.get("local_edits") if saved else None
            frames: list[np.ndarray] = []
            exp = int(saved.get("exposure") or 80) if saved else 80
            gain = int(saved.get("gain") or 2) if saved else 2
            br = int(saved.get("brightness") or 0) if saved else 0
            ct = int(saved.get("contrast") or 0) if saved else 0
            exp = max(9, min(625, exp)); gain = max(1, min(8, gain))
            for _ in range(5):
                if time.monotonic() >= deadline - 0.15:
                    break
                cam.set_manual(exposure=exp, gain=gain)
                cam.v4l2_set(brightness=br, contrast=ct, saturation=64, backlight_compensation=0)
                cam.grab(2, deadline)
                got = cam.grab(2, deadline)
                if not got:
                    break
                frames.extend(got)
                fr = got[-1]
                gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
                h, w = gray.shape[:2]
                c = gray[int(h * 0.18):int(h * 0.88), int(w * 0.18):int(w * 0.82)]
                luma = float(c.mean()) if c.size else float(gray.mean())
                clip = float((c >= 250).mean()) if c.size else 0.0
                if 78.0 <= luma <= 195.0 and clip < 0.05:
                    if time.monotonic() < deadline - 0.12:
                        frames.extend(cam.grab(2, deadline))
                    break
                if luma < 78.0:
                    if exp < 420:
                        exp = min(625, max(exp + 12, int(exp * 1.8)))
                    elif gain < 8:
                        gain += 1
                    else:
                        break
                else:
                    if exp > 9:
                        exp = max(9, int(exp / 1.8))
                    elif gain > 1:
                        gain -= 1
                    else:
                        break
            if edits:
                frames = [apply_local_edits(f, edits) for f in frames]
            res.frames = frames
        elif st["clipped"] > 0.02 or st["mean"] > 215.0 or st["p95"] >= 252.0:
            res.mode = "glare"
            tuned = next((p for p in profiles if p.get("light_class") == "glare"), None)
            edits = tuned.get("local_edits") if tuned else None
            # Tuned Light-Lab glare profiles first, then default minimum-exposure bracket.
            settings: list[tuple[int, int, int, int]] = []
            for p in profiles:
                if p.get("light_class") != "glare":
                    continue
                t = (int(p.get("exposure") or 9), int(p.get("gain") or 1),
                     max(-64, min(64, int(p.get("brightness") or 0))),
                     max(0, min(95, int(p.get("contrast") or 0))))
                if t not in settings:
                    settings.append(t)
                if len(settings) >= 4:
                    break
            for t in ((9, 1, 0, 0), (14, 1, 0, 0), (24, 1, 0, 0), (45, 1, 0, 0), (90, 1, 0, 0)):
                if t not in settings:
                    settings.append(t)
            frames: list[np.ndarray] = []
            for exp, gain, br, ct in settings:
                if time.monotonic() >= deadline - 0.15:
                    break
                cam.set_manual(exposure=exp, gain=gain)
                cam.v4l2_set(brightness=br, contrast=ct, saturation=64, backlight_compensation=0)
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
            frames.append(probe)
            if edits:
                frames = [apply_local_edits(f, edits) for f in frames]
            res.frames = frames
        else:
            res.mode = "normal"
            saved = next((p for p in profiles if p.get("light_class") == "normal"), None)
            edits = saved.get("local_edits") if saved else None
            if saved:
                cam.set_manual(exposure=int(saved.get("exposure") or 90), gain=int(saved.get("gain") or 2))
                cam.v4l2_set(brightness=int(saved.get("brightness") or 0), contrast=int(saved.get("contrast") or 0),
                             saturation=64, backlight_compensation=0)
            else:
                cam.set_manual(exposure=90, gain=2)
                cam.v4l2_set(brightness=0, contrast=0, saturation=64)
            time.sleep(0.02)
            frames = cam.grab(5, deadline)
            if not frames:
                frames = probe_frames
            if edits:
                frames = [apply_local_edits(f, edits) for f in frames]
            res.frames = frames
    finally:
        res.capture_ms = (time.monotonic() - t0) * 1000.0
        try:
            # Never leave the webcam stuck in a manual/low-brightness state.
            cam.set_auto()
        except Exception:
            pass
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
    lease = IlluminationLease(illum) if dark else None
    if lease is not None:
        lease.boost()
    try:
        deadline = time.monotonic() + duration_s
        manual = False
        while time.monotonic() < deadline and len(frames) < max_frames:
            f = cam.read()
            if f is not None:
                frames.append(f)
                if dark and not manual and len(frames) >= 8:
                    cur = FaceEngine.luma_stats(frames[-1])
                    if cur["center"] < 45.0 or cur["p95"] < 75.0:
                        cam.set_manual(exposure=360, gain=8)
                        manual = True
                        time.sleep(0.04)
            time.sleep(0.02)
    finally:
        if lease is not None:
            lease.restore()
    return frames
