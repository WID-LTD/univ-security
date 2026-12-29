"""Shared configuration and defaults for UNIV SECURITY."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("UNIV_DATA_DIR", "/var/lib/univ-security"))
RUN_DIR = Path(os.environ.get("UNIV_RUN_DIR", "/run/univ-security"))
# Emergency kill-switch marker outside the systemd RuntimeDirectory (which is
# removed when the service stops), world-readable so PAM skips biometrics silently.
EMERGENCY_RUN_MARKER = Path(os.environ.get("UNIV_EMERGENCY_MARKER", "/run/univ-security.disabled"))
SOCKET_PATH = Path(os.environ.get("UNIV_SOCKET", str(RUN_DIR / "daemon.sock")))
MODELS_DIR = Path(os.environ.get("UNIV_MODELS", str(PKG_ROOT / "models")))
AUDIT_LOG = DATA_DIR / "audit.jsonl"
GALLERY_DIR = DATA_DIR / "users"

# Model files and expected SHA-256 (None = not pinned yet)
MODEL_FILES = {
    "yunet": "yunet.onnx",
    "arcface": "arcface_mbf.onnx",
    "liveness": "minifasnet_v2.onnx",
    "face_mesh": "face_mesh.onnx",
}


@dataclass
class Policy:
    """Authentication policy. All thresholds are conservative defaults."""

    match_threshold: float = 0.50
    # A face whose anti-spoof "real" probability is below this is rejected.
    liveness_threshold: float = 0.70
    # Eye/nose/mouth landmark geometry consistency (normalized eye-distance units)
    geometry_max_dist: float = 0.20
    # Dense 3D mesh shape guard (canonical eye-distance units, robust RMS).
    # Checked only when an encrypted mesh packet is present for the user.
    mesh_max_dist: float = 0.42
    # Adaptive (aging / accessory) memory
    max_adaptive_slots: int = 8
    adaptive_interval_hours: float = float(os.environ.get("UNIV_ADAPTIVE_INTERVAL_H", "12"))
    adaptive_min_confidence: float = 0.65
    adaptive_drift_floor: float = 0.30
    adaptive_novelty_max_sim: float = 0.96
    # Rate limiting: face-only non-matches
    max_face_failures: int = 5
    failure_window_s: float = 600.0
    rate_limit_pause_s: float = 300.0
    # Attempt budget (seconds). PAM client timeout is slightly smaller.
    attempt_timeout_s: float = 2.4
    # Quality gates
    min_face_px: int = 48
    min_sharpness: float = 8.0
    max_embed_time_ms: float = 400.0


@dataclass
class Runtime:
    policy: Policy = field(default_factory=Policy)
    data_dir: Path = DATA_DIR
    models_dir: Path = MODELS_DIR
