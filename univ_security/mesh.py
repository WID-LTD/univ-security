"""Dense live 3D face mesh (468 landmarks) + canonical shape comparison.

The model is the lightweight ONNX MediaPipe Face Mesh (192x192 RGB -> 468 x
(x,y,z) + face-presence score), Apache-2.0, extracted from the yakhyo ONNX
export. It runs directly on ONNX Runtime (no MediaPipe/TensorFlow dependency)
and is fast enough to run live during setup and unlock.

A single RGB webcam cannot measure metric depth. The model predicts a 3D mesh
from the face crop; z is relative depth on the crop scale. For matching we
canonicalise the mesh by the eye line (roll), centre and inter-ocular scale, so
normal head distance and tilt do not affect the shape vector.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .ov_backend import OpenVINOSession

# MediaPipe Face Mesh landmark indices used for canonicalisation.
RIGHT_EYE_OUTER = 33
LEFT_EYE_OUTER = 263
NUM_LANDMARKS = 468
# Indices retained for shape distance: full mesh is stored; a robust subset of
# stable skin/contour points is used for the geometry distance so expression
# movement around the mouth/eyelids does not dominate. We still keep all 468
# points in the encrypted packet for future use and live display.
STABLE_INDICES = np.array([
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379,
    378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127,
    162, 21, 54, 103, 67, 109,  # face oval
    33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7,
    263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249,
    168, 6, 197, 195, 5, 4, 1, 19, 94, 2,  # nose bridge/tip
    98, 97, 326, 327, 294, 278, 344, 440, 275, 45, 220, 237, 134, 51, 281, 363,
    456, 70, 63, 105, 66, 107, 336, 296, 334, 293, 300, 276, 283, 282, 295,
], dtype=np.int32)


class FaceMeshEngine:
    def __init__(self, model_path: Path | str, device: str = "GPU"):
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"missing face mesh model: {path}")
        self.session = OpenVINOSession(str(model_path), device=device,
                                       input_shape=(1, 3, 192, 192))
        self.input_name = self.session.input_name
        self.input_size = 192
        self.num_landmarks = 468
        try:
            shape = self.session.output_names
            # OpenVINO output shape detection via compiled model
            if self.session._compiled is not None:
                out_shape = self.session._compiled.outputs[0].shape
                if len(out_shape) >= 2 and isinstance(out_shape[1], int):
                    self.num_landmarks = int(out_shape[1])
        except Exception:
            pass
        self._warm()

    def _warm(self) -> None:
        x = np.zeros((1, 3, self.input_size, self.input_size), dtype=np.float32)
        self.session.run(None, {self.input_name: x})

    def _roi(self, det, margin: float = 0.25):
        x1, y1 = float(det.x), float(det.y)
        x2, y2 = float(det.x + det.w), float(det.y + det.h)
        side = (1.0 + 2.0 * margin) * max(x2 - x1, y2 - y1)
        angle = 0.0
        try:
            kp = np.asarray(det.landmarks, dtype=np.float64).reshape(5, 2)
            dx, dy = kp[1] - kp[0]
            angle = float(np.degrees(np.arctan2(dy, dx)))
        except Exception:
            pass
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0, max(side, 8.0), angle

    def extract(self, frame_bgr: np.ndarray, det) -> tuple[np.ndarray, np.ndarray, float] | None:
        """Return (full_frame_points[N,3], canonical_points[N,3], score) or None."""
        if frame_bgr is None or frame_bgr.size == 0 or det is None:
            return None
        cx, cy, side, angle = self._roi(det)
        out = self.input_size
        matrix = cv2.getRotationMatrix2D((cx, cy), angle, out / side)
        matrix[0, 2] += out / 2.0 - cx
        matrix[1, 2] += out / 2.0 - cy
        crop = cv2.warpAffine(frame_bgr, matrix, (out, out), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
        rgb = crop[:, :, ::-1].astype(np.float32) / 255.0
        blob = np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))[None, ...])
        try:
            landmarks, score = self.session.run(None, {self.input_name: blob})
        except Exception:
            return None
        pts = np.asarray(landmarks[0], dtype=np.float32).copy()
        inv = cv2.invertAffineTransform(matrix)
        pts[:, :2] = pts[:, :2] @ inv[:, :2].T + inv[:, 2]
        pts[:, 2] *= side / float(out)
        presence = float(1.0 / (1.0 + np.exp(-float(np.asarray(score).reshape(-1)[0]))))
        if presence < 0.30:
            return None
        canonical = canonicalize_mesh(pts)
        return pts, canonical, presence


def canonicalize_mesh(points: np.ndarray) -> np.ndarray:
    """Centre, remove in-plane roll and scale a 468x3 mesh by inter-ocular distance."""
    p = np.asarray(points, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3 or p.shape[0] < LEFT_EYE_OUTER + 1:
        raise ValueError("mesh must be Nx3")
    re = p[RIGHT_EYE_OUTER, :2]
    le = p[LEFT_EYE_OUTER, :2]
    v = le - re
    inter = float(np.linalg.norm(v))
    if inter < 1e-4:
        inter = float(np.sqrt(np.mean(np.sum((p[:, :2] - p[:, :2].mean(axis=0)) ** 2, axis=1))))
    inter = max(inter, 1e-4)
    ang = float(np.arctan2(v[1], v[0]))
    c, s = np.cos(-ang), np.sin(-ang)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    center = np.array([(re[0] + le[0]) / 2.0, (re[1] + le[1]) / 2.0,
                       float(p[:, 2].mean())], dtype=np.float64)
    q = (p - center) @ rot.T
    q = q / inter
    return q.astype(np.float32)


def mesh_distance(query: np.ndarray, reference: np.ndarray) -> float:
    """Robust RMS distance between two canonical meshes.

    Uses the stable face-oval/nose/eye contour subset and ignores the worst 8%
    of points to tolerate brief expressions and small landmark jitter.
    """
    a = np.asarray(query, dtype=np.float64)
    b = np.asarray(reference, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 3:
        return 99.0
    idx = STABLE_INDICES[STABLE_INDICES < a.shape[0]]
    d = np.linalg.norm(a[idx] - b[idx], axis=1)
    if d.size == 0:
        return 99.0
    keep = max(8, int(d.size * 0.92))
    d = np.sort(d)[:keep]
    return float(np.sqrt(np.mean(d * d)))


def texture_similarity(query: list[float] | np.ndarray, reference: list[float] | np.ndarray) -> float | None:
    """Cosine similarity of two dense texture descriptors (diagnostic/auxiliary)."""
    a = np.asarray(query, dtype=np.float64).reshape(-1)
    b = np.asarray(reference, dtype=np.float64).reshape(-1)
    if a.size == 0 or a.shape != b.shape:
        return None
    den = float(np.linalg.norm(a) * np.linalg.norm(b))
    if den < 1e-9:
        return None
    return float(np.clip(np.dot(a, b) / den, -1.0, 1.0))


def best_texture_similarity(textures: list[list[float]], query: list[float]) -> float | None:
    best = None
    for ref in textures or []:
        s = texture_similarity(query, ref)
        if s is None:
            continue
        if best is None or s > best:
            best = s
    return best


def best_mesh_distance(meshes: list[np.ndarray], query: np.ndarray) -> float | None:
    if not meshes:
        return None
    best = None
    for ref in meshes:
        d = mesh_distance(query, ref)
        if best is None or d < best:
            best = d
    return best
