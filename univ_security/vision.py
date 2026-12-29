"""Vision engine: YuNet detection + ArcFace (w600k_mbf) embeddings + MiniFASNet PAD."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

# Standard ArcFace 112x112 5-point template (eyes, nose, mouth corners)
ARCFACE_TEMPLATE = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


@dataclass
class Detection:
    x: float
    y: float
    w: float
    h: float
    score: float
    landmarks: np.ndarray  # (5,2)

    @property
    def area(self) -> float:
        return self.w * self.h

    @property
    def center(self) -> tuple[float, float]:
        return self.x + self.w / 2.0, self.y + self.h / 2.0


class FaceEngine:
    def __init__(self, models_dir: Path | str, intra_op_threads: int | None = None):
        self.models_dir = Path(models_dir)
        if intra_op_threads:
            so = ort.SessionOptions()
            so.intra_op_num_threads = int(intra_op_threads)
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._so = so
        else:
            self._so = None
        yunet = self.models_dir / "yunet.onnx"
        arc = self.models_dir / "arcface_mbf.onnx"
        liveness = self.models_dir / "minifasnet_v2.onnx"
        for p in (yunet, arc, liveness):
            if not p.exists():
                raise FileNotFoundError(f"missing model: {p}")
        self.detector = cv2.FaceDetectorYN.create(
            str(yunet), "", (640, 480), 0.55, 0.4, 5000
        )
        providers = ["CPUExecutionProvider"]
        self.arc = ort.InferenceSession(str(arc), sess_options=self._so, providers=providers)
        self.pad = ort.InferenceSession(str(liveness), sess_options=self._so, providers=providers)
        self._arc_input = self.arc.get_inputs()[0].name
        self._pad_input = self.pad.get_inputs()[0].name
        self.mesh_engine = None
        mesh_path = self.models_dir / "face_mesh.onnx"
        if mesh_path.exists():
            try:
                from .mesh import FaceMeshEngine
                self.mesh_engine = FaceMeshEngine(mesh_path, session_options=self._so)
            except Exception:
                self.mesh_engine = None
        self._warm()

    def _warm(self) -> None:
        dummy = np.zeros((1, 3, 112, 112), dtype=np.float32)
        self.arc.run(None, {self._arc_input: dummy})
        self.pad.run(None, {self._pad_input: np.zeros((1, 3, 80, 80), dtype=np.float32)})
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        try:
            self.detect(img)
        except Exception:
            pass

    # -- detection --------------------------------------------------------
    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        if frame_bgr is None or frame_bgr.size == 0:
            return []
        h, w = frame_bgr.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(frame_bgr)
        out: list[Detection] = []
        if faces is None:
            return out
        for f in faces:
            x, y, fw, fh = [float(v) for v in f[:4]]
            score = float(f[-1]) if len(f) >= 15 else 1.0
            kps = np.asarray(f[4:14], dtype=np.float32).reshape(5, 2)
            if fw <= 0 or fh <= 0:
                continue
            out.append(Detection(x, y, fw, fh, score, kps))
        out.sort(key=lambda d: d.area * d.score, reverse=True)
        return out

    def detect_best(self, frame_bgr: np.ndarray, thorough: bool = False):
        """Detect a face, retrying gamma-lifted / contrast-enhanced / resized views.

        Returns (work_frame, detections, method). ``work_frame`` has the same
        pixel coordinates as the returned detections and is the frame that
        should be used for alignment/relighting (a gamma-lifted copy when the
        raw frame was too dark/backlit for the detector).
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return frame_bgr, [], "none"
        dets = self.detect(frame_bgr)
        if dets:
            return frame_bgr, dets, "raw"
        from .light_edit import gamma_lift
        gammas = (0.65, 0.50, 0.38, 0.25) if thorough else (0.55, 0.38, 0.25)
        for gamma in gammas:
            work = gamma_lift(frame_bgr, gamma)
            dets = self.detect(work)
            if dets:
                return work, dets, f"gamma_{gamma}"
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        for clip in ((2.5, 4.5) if thorough else (3.0,)):
            work = cv2.cvtColor(cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(gray),
                                cv2.COLOR_GRAY2BGR)
            dets = self.detect(work)
            if dets:
                return work, dets, f"clahe_{clip}"
        variants = []
        if thorough:
            eq = cv2.equalizeHist(gray)
            variants.append(("equalized", cv2.cvtColor(eq, cv2.COLOR_GRAY2BGR)))
        for scale in ((1.5,) if not thorough else (1.5, 2.0, 0.65)):
            interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
            big = cv2.resize(frame_bgr, None, fx=scale, fy=scale, interpolation=interp)
            variants.append((f"scale_{scale}", big))
        for name, work in variants:
            dets = self.detect(work)
            if not dets:
                continue
            scale = frame_bgr.shape[1] / float(work.shape[1])
            scaled = [Detection(d.x * scale, d.y * scale, d.w * scale, d.h * scale,
                                d.score, d.landmarks * scale) for d in dets]
            return frame_bgr, scaled, name
        return frame_bgr, [], "none"

    # -- alignment / embedding --------------------------------------------
    @staticmethod
    def align(frame_bgr: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
        src = np.asarray(landmarks, dtype=np.float32).reshape(-1, 2)
        m, _ = cv2.estimateAffinePartial2D(src, ARCFACE_TEMPLATE, method=cv2.LMEDS)
        if m is None:
            m = cv2.getAffineTransform(src[:3], ARCFACE_TEMPLATE[:3])
        return cv2.warpAffine(frame_bgr, m, (112, 112), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def embed(self, aligned_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB)
        blob = (rgb.astype(np.float32) - 127.5) / 127.5
        blob = np.transpose(blob, (2, 0, 1))[None, ...]
        out = self.arc.run(None, {self._arc_input: blob})[0][0].astype(np.float32)
        n = float(np.linalg.norm(out))
        return out / max(n, 1e-9)

    def embedding_views(self, frame_bgr: np.ndarray, det: Detection,
                        relight: bool = True, target_luma: float = 108.0):
        """Embedding variants for poor/coloured lighting, shared by every caller.

        Returns ``(views, fill_info, quality, color_info)`` where views is a list
        of ``(tag, aligned_bgr, embedding)``. The raw view is always kept; when
        the face is dim/backlit a relit view is added; when there is a strong
        colour cast a grey-world corrected view is added. Matching takes the
        best score across the enrolled anchors and these query views.
        """
        from .light_edit import gamma_lift, normalize_color_cast, relight_face

        q = self.face_quality(frame_bgr, det)
        luma = float(q.get("luma", 0.0))
        raw = self.align(frame_bgr, det.landmarks)
        views: list[tuple[str, np.ndarray, np.ndarray]] = [("raw", raw, self.embed(raw))]
        work = frame_bgr
        fill: dict = {}
        # Very dim frames: lift shadows first so the image feeding ArcFace is
        # actually usable, instead of multiplying near-black noise by a small
        # capped gain. The raw view stays available for matching too.
        if luma < 58.0:
            try:
                gamma = 0.56 if luma < 26.0 else 0.72
                gamma_frame = gamma_lift(frame_bgr, gamma)
                g_aligned = self.align(gamma_frame, det.landmarks)
                views.append(("gamma_dark", g_aligned, self.embed(g_aligned)))
                work = gamma_frame
                fill = {"applied": True, "gamma": gamma, "stage": "shadow_lift"}
                q = self.face_quality(work, det)
                luma = float(q.get("luma", luma))
            except Exception:
                work, fill = frame_bgr, {}
        if relight and luma < 125.0:
            try:
                gain_cap = 6.0 if luma < 52.0 else 3.2
                work, rfill = relight_face(work, (det.x, det.y, det.w, det.h),
                                           target_luma=target_luma, max_gain=gain_cap)
                if rfill.get("applied"):
                    fill = {**fill, **rfill}
                else:
                    work = work if fill.get("applied") else frame_bgr
            except Exception:
                pass
        base = raw if work is frame_bgr else self.align(work, det.landmarks)
        if work is not frame_bgr and fill.get("applied"):
            tag = "relit" if "gain" in fill else "gamma_dark"
            if not any(v[0] == tag for v in views):
                views.append((tag, base, self.embed(base)))
        norm, cinfo = normalize_color_cast(base, strength=0.88)
        if cinfo.get("applied"):
            views.append(("color_norm", norm, self.embed(norm)))
        # De-duplicate views by tag, preserving the best (first) version.
        seen_tags: set[str] = set()
        unique = []
        for item in views:
            if item[0] not in seen_tags:
                seen_tags.add(item[0])
                unique.append(item)
        return unique, fill, q, cinfo

    def face_mesh(self, frame_bgr: np.ndarray, det: Detection):
        """Return (full_frame_points, canonical_points, score) or None."""
        if getattr(self, "mesh_engine", None) is None or det is None:
            return None
        try:
            return self.mesh_engine.extract(frame_bgr, det)
        except Exception:
            return None

    def face_texture(self, aligned_bgr: np.ndarray) -> list[float]:
        """Compact dense texture descriptor covering the whole aligned face.

        Numeric only (no pixels/images are stored): a 16x16 CLAHE-normalised
        luminance grid (all face regions) plus 4x4 chroma grids. Stored inside
        the encrypted mesh packet alongside the 468x3 canonical mesh.
        """
        from .light_edit import normalize_color_cast
        if aligned_bgr is None or aligned_bgr.size == 0:
            return []
        norm, _ = normalize_color_cast(aligned_bgr, strength=0.9)
        lab = cv2.cvtColor(norm, cv2.COLOR_BGR2LAB)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lum = clahe.apply(lab[:, :, 0])
        grid = cv2.resize(lum, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32).reshape(-1)
        grid = (grid - float(grid.mean())) / max(float(grid.std()), 1e-4)
        parts = [np.clip(grid, -4.0, 4.0)]
        for c in (1, 2):
            ch = cv2.resize(lab[:, :, c].astype(np.float32), (4, 4), interpolation=cv2.INTER_AREA).reshape(-1)
            ch = (ch - 128.0) / 64.0
            parts.append(np.clip(ch, -4.0, 4.0))
        vec = np.concatenate(parts).astype(np.float32)
        return [round(float(x), 4) for x in vec]

    # -- passive liveness (MiniFASNet) ------------------------------------
    def liveness_probs(self, frame_bgr: np.ndarray, bbox: tuple[float, float, float, float]) -> np.ndarray:
        x, y, w, h = bbox
        cx, cy = x + w / 2.0, y + h / 2.0
        side = max(w, h) * 2.7
        x1, y1 = int(round(cx - side / 2)), int(round(cy - side / 2))
        x2, y2 = int(round(cx + side / 2)), int(round(cy + side / 2))
        fh, fw = frame_bgr.shape[:2]
        x1c, y1c = max(0, x1), max(0, y1)
        x2c, y2c = min(fw, x2), min(fh, y2)
        if x2c - x1c < 8 or y2c - y1c < 8:
            return np.array([0.0, 0.0, 1.0], dtype=np.float32)
        crop = frame_bgr[y1c:y2c, x1c:x2c]
        # replicate-pad to keep the face centered when the expanded box leaves the frame
        pad_l, pad_t = x1c - x1, y1c - y1
        pad_r, pad_b = x2 - x2c, y2 - y2c
        if any((pad_l, pad_t, pad_r, pad_b)):
            crop = cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)
        crop = cv2.resize(crop, (80, 80), interpolation=cv2.INTER_LINEAR)
        blob = np.transpose(crop.astype(np.float32), (2, 0, 1))[None, ...]
        logits = self.pad.run(None, {self._pad_input: blob})[0][0].astype(np.float64)
        e = np.exp(logits - logits.max())
        return (e / e.sum()).astype(np.float32)

    # -- quality ----------------------------------------------------------
    @staticmethod
    def face_quality(frame_bgr: np.ndarray, det: Detection) -> dict:
        fh, fw = frame_bgr.shape[:2]
        x1 = max(0, int(det.x)); y1 = max(0, int(det.y))
        x2 = min(fw, int(det.x + det.w)); y2 = min(fh, int(det.y + det.h))
        if x2 - x1 < 8 or y2 - y1 < 8:
            return {"ok": False, "sharpness": 0.0, "luma": 0.0, "size": 0}
        crop = frame_bgr[y1:y2, x1:x2]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        luma = float(gray.mean())
        return {"ok": True, "sharpness": sharp, "luma": luma, "size": int(min(det.w, det.h))}

    # -- simulated conditions at enrollment -------------------------------
    @staticmethod
    def simulate_variants(aligned_bgr: np.ndarray) -> list[tuple[str, np.ndarray]]:
        """Offline simulated dark/glare/glasses/mask variants (no AI generation)."""
        img = aligned_bgr.astype(np.float32)
        H, W = img.shape[:2]
        rng = np.random.default_rng(42)
        out: list[tuple[str, np.ndarray]] = []

        def noisy(x: np.ndarray, sigma: float) -> np.ndarray:
            return np.clip(x + rng.normal(0, sigma, x.shape), 0, 255).astype(np.uint8)

        # low-light / screen-lit approximations (exposure scale + gamma + sensor noise)
        dark1 = 255.0 * np.power(np.clip(img / 255.0, 0, 1), 1.25) * 0.28
        out.append(("sim_dark", noisy(dark1, 4.0)))
        dark2 = 255.0 * np.power(np.clip(img / 255.0, 0, 1), 1.45) * 0.14
        out.append(("sim_dark_deep", noisy(dark2, 6.0)))
        # Dark ambient light lifted by a phone/laptop screen: shadows raised
        # more than highlights, keeping the face usable for recognition.
        screen_dark = 255.0 * np.power(np.clip(img / 255.0, 0, 1), 0.72) * 0.52
        out.append(("sim_dark_screen", noisy(screen_dark, 3.0)))

        # glare / over-exposure approximations (gain + clipping + loss of contrast)
        for tag, gain in (("sim_glare_mid", 1.7), ("sim_glare_high", 2.6)):
            g = 255.0 * np.clip((img / 255.0) * gain, 0, 1)
            g = np.clip((g - 128) * 0.75 + 140, 0, 255)
            out.append((tag, g.astype(np.uint8)))

        # coloured-light casts (screen / LED lighting); BGR channel multipliers
        for tag, mult, gamma in (
            ("sim_cast_red", (0.52, 0.58, 1.42), 1.05),
            ("sim_cast_green", (0.58, 1.38, 0.62), 1.05),
            ("sim_cast_blue", (1.45, 0.72, 0.56), 1.05),
            ("sim_cast_warm", (0.70, 0.92, 1.28), 0.95),
            ("sim_cast_cool", (1.28, 0.96, 0.76), 1.0),
        ):
            cast = img * np.asarray(mult, dtype=np.float32)[None, None, :]
            cast = 255.0 * np.power(np.clip(cast / 255.0, 0, 1), gamma)
            out.append((tag, noisy(cast, 2.2)))

        # synthetic glasses: frames + lens reflections
        gl = aligned_bgr.copy()
        frame_col = (20, 20, 25)
        cv2.rectangle(gl, (18, 36), (52, 56), frame_col, 2)
        cv2.rectangle(gl, (60, 36), (94, 56), frame_col, 2)
        cv2.line(gl, (52, 43), (60, 43), frame_col, 2)
        cv2.line(gl, (18, 43), (8, 46), frame_col, 2)
        cv2.line(gl, (94, 43), (104, 46), frame_col, 2)
        overlay = gl.copy()
        cv2.rectangle(overlay, (21, 39), (34, 53), (235, 240, 245), -1)
        cv2.rectangle(overlay, (63, 39), (74, 53), (230, 238, 245), -1)
        gl = cv2.addWeighted(overlay, 0.28, gl, 0.72, 0)
        out.append(("sim_glasses", gl))

        # synthetic mask covering nose/mouth/chin
        mk = aligned_bgr.copy()
        pts = np.array([[16, 62], [96, 62], [92, 111], [20, 111]], dtype=np.int32)
        overlay = mk.copy()
        cv2.fillConvexPoly(overlay, pts, (190, 205, 220))
        cv2.polylines(overlay, [pts], True, (120, 140, 165), 2)
        cv2.line(overlay, (30, 84), (82, 84), (150, 165, 185), 1)
        mk = cv2.addWeighted(overlay, 0.82, mk, 0.18, 0)
        out.append(("sim_mask", mk))

        # glasses + mask combined
        gm = mk.copy()
        cv2.rectangle(gm, (18, 36), (52, 56), frame_col, 2)
        cv2.rectangle(gm, (60, 36), (94, 56), frame_col, 2)
        cv2.line(gm, (52, 43), (60, 43), frame_col, 2)
        out.append(("sim_glasses_mask", gm))

        # simulated aging (colour/gray shift + fine line texture; used for lifelong memory)
        for tag, strength in (("sim_aging", 0.55), ("sim_aging_plus", 1.0)):
            base = aligned_bgr.astype(np.float32)
            gray = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2GRAY)
            gray3 = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR).astype(np.float32)
            age = base * (1.0 - 0.28 * strength) + gray3 * (0.28 * strength)
            age[..., 2] *= (1.0 + 0.05 * strength)   # warmer (BGR: red channel)
            age[..., 0] *= (1.0 - 0.04 * strength)
            age = np.clip(age, 0, 255).astype(np.uint8)
            lines = age.copy()
            # forehead lines, crow's feet, nasolabial folds
            for y in (20, 26, 32):
                cv2.line(lines, (40, y), (72, y), (105, 90, 80), 1)
            for dx in (0, 1):
                cv2.line(lines, (27 + dx, 49), (20, 45), (105, 90, 80), 1)
                cv2.line(lines, (85 - dx, 49), (92, 45), (105, 90, 80), 1)
                cv2.line(lines, (32, 94), (24, 88), (105, 90, 80), 1)
                cv2.line(lines, (80, 94), (88, 88), (105, 90, 80), 1)
            age = cv2.addWeighted(lines, 0.45 * strength, age, 1.0 - 0.45 * strength, 0)
            age = cv2.GaussianBlur(age, (3, 3), 0)
            out.append((tag, age))
        return out

    @staticmethod
    def luma_stats(frame_bgr: np.ndarray) -> dict:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        c = gray[int(h * 0.2):int(h * 0.85), int(w * 0.2):int(w * 0.8)]
        return {
            "mean": float(gray.mean()),
            "center": float(c.mean()) if c.size else float(gray.mean()),
            "p95": float(np.percentile(c, 95)) if c.size else float(np.percentile(gray, 95)),
            "clipped": float((c >= 250).mean()) if c.size else float((gray >= 250).mean()),
            "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        }


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


def landmark_geometry(landmarks: np.ndarray) -> np.ndarray:
    """Eye / nose / mouth-corner geometric ratios in an eye-aligned frame.

    Features (all normalized by the inter-ocular distance so they are invariant to
    camera distance):
      nose x/y, mouth-centre x/y, mouth width, mouth tilt, eye-line tilt,
      nose-to-mouth vertical distance.
    Stored alongside the 512-d embedding at enrollment and checked at verification
    as a secondary identity guard (eyes, nose, mouth layout).
    """
    p = np.asarray(landmarks, dtype=np.float64).reshape(5, 2)
    re, le, nose, rm, lm = p
    eye_mid = (re + le) / 2.0
    ex = le - re
    inter = float(np.linalg.norm(ex)) + 1e-6
    ex = ex / inter
    ey = np.array([-ex[1], ex[0]], dtype=np.float64)
    if ey[1] < 0:
        ey = -ey

    def coords(v):
        d = v - eye_mid
        return float(np.dot(d, ex) / inter), float(np.dot(d, ey) / inter)

    nx, ny = coords(nose)
    rmx, rmy = coords(rm)
    lmx, lmy = coords(lm)
    mx, my = (rmx + lmx) / 2.0, (rmy + lmy) / 2.0
    mouth_w = float(np.linalg.norm(lm - rm) / inter)
    mouth_tilt = float((lm[1] - rm[1]) / inter)
    eye_tilt = float((le[1] - re[1]) / inter)
    nose_to_mouth = my - ny
    return np.array([nx, ny, mx, my, mouth_w, mouth_tilt, eye_tilt, nose_to_mouth], dtype=np.float32)


def geometry_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Root-mean-square difference of geometry feature vectors."""
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    if a.size != b.size:
        return 99.0
    return float(np.sqrt(np.mean((a - b) ** 2)))


def select_primary_face(dets: list[Detection], frame_w: int, frame_h: int) -> Detection | None:
    """Pick the single user looking straight at the camera (largest, centred, upright).

    Other people in the frame are deliberately ignored (and blurred in the preview).
    """
    best = None
    best_score = -1.0
    for d in dets:
        if d.w < 0.06 * frame_w or d.h < 0.06 * frame_h:
            continue
        ar = d.h / max(d.w, 1.0)
        if ar < 0.80 or ar > 1.95:
            continue
        cx, cy = d.center
        cpen = ((cx - frame_w / 2.0) / (0.34 * frame_w)) ** 2 + ((cy - frame_h * 0.47) / (0.38 * frame_h)) ** 2
        # upright / frontal check from the eye line
        kps = d.landmarks
        tilt = abs(float(kps[1][1] - kps[0][1])) / (abs(float(kps[1][0] - kps[0][0])) + 1e-6)
        if tilt > 0.45:
            continue
        score = d.area * d.score * math.exp(-cpen) * math.exp(-(tilt / 0.30) ** 2)
        if score > best_score:
            best_score = score
            best = d
    return best
