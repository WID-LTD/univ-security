"""Persistent gallery: anchor templates + drift-bounded adaptive memory + audit chain."""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from .config import DATA_DIR, GALLERY_DIR, AUDIT_LOG, Policy

USER_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


class GalleryError(Exception):
    pass


def _now() -> float:
    return time.time()


def _ensure_private_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(p, 0o700)
    except OSError:
        pass


class Gallery:
    def __init__(self, data_dir: Path | str | None = None, policy: Policy | None = None):
        self.data_dir = Path(data_dir or DATA_DIR)
        self.users_dir = self.data_dir / "users" if data_dir is None else self.data_dir / "users"
        self.audit_path = self.data_dir / "audit.jsonl"
        self.policy = policy or Policy()
        self._lock = threading.RLock()
        _ensure_private_dir(self.data_dir)
        _ensure_private_dir(self.users_dir)

    # -- paths / validation ----------------------------------------------
    @staticmethod
    def validate_user(username: str) -> str:
        if not isinstance(username, str) or not USER_RE.match(username):
            raise GalleryError("invalid username")
        return username

    def user_path(self, username: str) -> Path:
        return self.users_dir / f"{self.validate_user(username)}.json"

    # -- load / save ------------------------------------------------------
    def load(self, username: str) -> dict | None:
        p = self.user_path(username)
        if not p.exists():
            return None
        try:
            data = json.loads(p.read_text())
        except Exception as exc:  # corrupted file: fail closed
            raise GalleryError(f"gallery unreadable: {exc}") from exc
        if not isinstance(data, dict) or "anchors" not in data:
            raise GalleryError("gallery malformed")
        return data

    def save(self, username: str, gallery: dict) -> None:
        p = self.user_path(username)
        gallery["version"] = 1
        gallery["username"] = username
        gallery["updated"] = _now()
        if "created" not in gallery:
            gallery["created"] = gallery["updated"]
        fd, tmp = tempfile.mkstemp(prefix=".gal-", dir=str(self.users_dir))
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(gallery, f, separators=(",", ":"), sort_keys=True)
                f.flush()
                os.fsync(f.fileno())
            os.chmod(tmp, 0o600)
            os.replace(tmp, p)
        finally:
            if os.path.exists(tmp):
                try:
                    os.unlink(tmp)
                except OSError:
                    pass

    def list_users(self) -> list[str]:
        return sorted(p.stem for p in self.users_dir.glob("*.json"))

    def delete(self, username: str) -> bool:
        with self._lock:
            p = self.user_path(username)
            if p.exists():
                p.unlink()
                self.audit({"event": "delete_user", "user": username})
                return True
            return False

    # -- enrollment -------------------------------------------------------
    def enroll(self, username: str, records: list[dict], append: bool = False,
               condition: str = "plain") -> dict:
        """records: [{embedding: list[float], source: str, condition: str}]"""
        if not records:
            raise GalleryError("no embeddings to enroll")
        with self._lock:
            existing = self.load(username) if append else None
            g = existing if existing else {
                "anchors": [], "adaptive": [], "last_adaptive_ts": None,
                "created": _now(),
            }
            for r in records:
                emb = [float(x) for x in r["embedding"]]
                if len(emb) != 512:
                    raise GalleryError("embedding must be 512-d")
                rec = {
                    "emb": emb,
                    "condition": str(r.get("condition", condition)),
                    "source": str(r.get("source", "enroll")),
                    "ts": _now(),
                }
                geom = r.get("geometry")
                if isinstance(geom, (list, tuple)) and len(geom) == 8:
                    try:
                        vals = [float(x) for x in geom]
                        if all(np.isfinite(vals)):
                            rec["geometry"] = vals
                    except (TypeError, ValueError):
                        pass
                g["anchors"].append(rec)
            # bound anchor growth but keep all real captures; cap simulated to avoid bloat
            g["anchors"] = g["anchors"][-64:]
            self.save(username, g)
            self.audit({"event": "enroll", "user": username, "records": len(records),
                        "append": append, "condition": condition})
            return g

    # -- matching ---------------------------------------------------------
    def match(self, gallery: dict, emb: np.ndarray) -> dict:
        q = np.asarray(emb, dtype=np.float32).reshape(-1)
        best = {"sim": -1.0, "source": None, "condition": None, "index": -1}
        anchor_sims: list[float] = []
        adaptive_sims: list[float] = []
        for source in ("anchors", "adaptive"):
            for i, rec in enumerate(gallery.get(source, [])):
                v = np.asarray(rec["emb"], dtype=np.float32)
                s = float(np.dot(q, v))
                if source == "anchors":
                    anchor_sims.append(s)
                else:
                    adaptive_sims.append(s)
                if s > best["sim"]:
                    best = {"sim": s, "source": source,
                            "condition": rec.get("condition"), "index": i}
        best["anchor_max"] = max(anchor_sims) if anchor_sims else -1.0
        best["adaptive_max"] = max(adaptive_sims) if adaptive_sims else -1.0
        return best

    def geometry_distance(self, gallery: dict, geom) -> float | None:
        """Minimum RMS distance from query eye/nose/mouth geometry to enrolled anchors."""
        if geom is None:
            return None
        q = np.asarray(geom, dtype=np.float64).reshape(-1)
        if q.size != 8 or not np.all(np.isfinite(q)):
            return None
        best = None
        for rec in gallery.get("anchors", []):
            g = rec.get("geometry")
            if not isinstance(g, list) or len(g) != 8:
                continue
            d = float(np.sqrt(np.mean((q - np.asarray(g, dtype=np.float64)) ** 2)))
            if best is None or d < best:
                best = d
        return best

    # -- adaptive memory --------------------------------------------------
    def maybe_adapt(self, username: str, gallery: dict, emb: np.ndarray,
                    best: dict, now: float | None = None) -> tuple[bool, str]:
        """Add an adaptive template only under strict drift-bounded gates."""
        now = _now() if now is None else now
        p = self.policy
        if best["sim"] < max(p.match_threshold, p.adaptive_min_confidence):
            return False, "confidence_too_low"
        if best["anchor_max"] < p.adaptive_drift_floor:
            return False, "anchor_drift_guard"
        last = gallery.get("last_adaptive_ts")
        interval = p.adaptive_interval_hours * 3600.0
        if last is not None and (now - float(last)) < interval:
            return False, "time_gate"
        adaptive = gallery.setdefault("adaptive", [])
        if adaptive:
            max_sim = max(float(np.dot(np.asarray(emb, np.float32), np.asarray(r["emb"], np.float32)))
                          for r in adaptive)
            if max_sim > p.adaptive_novelty_max_sim:
                return False, "novelty_gate"
        with self._lock:
            adaptive.append({
                "emb": [float(x) for x in np.asarray(emb, dtype=np.float32).reshape(-1)],
                "condition": best.get("condition") or "live",
                "source": "adaptive",
                "ts": now,
            })
            if len(adaptive) > p.max_adaptive_slots:
                del adaptive[: len(adaptive) - p.max_adaptive_slots]
            gallery["last_adaptive_ts"] = now
            self.save(username, gallery)
            self.audit({"event": "adaptive_update", "user": username,
                        "sim": round(best["sim"], 4),
                        "anchor_max": round(best["anchor_max"], 4)})
            return True, "updated"

    # -- audit log (hash-chained) -----------------------------------------
    def audit(self, entry: dict) -> None:
        with self._lock:
            try:
                _ensure_private_dir(self.data_dir)
                prev = "GENESIS"
                if self.audit_path.exists():
                    try:
                        lines = self.audit_path.read_text(errors="ignore").strip().splitlines()
                        if lines:
                            prev = json.loads(lines[-1]).get("hash", "GENESIS")
                    except Exception:
                        prev = "GENESIS"
                rec = dict(entry)
                rec["ts"] = rec.get("ts", _now())
                rec["prev"] = prev
                body = json.dumps(rec, sort_keys=True, separators=(",", ":"))
                rec["hash"] = hashlib.sha256((prev + body).encode()).hexdigest()
                with open(self.audit_path, "a") as f:
                    f.write(json.dumps(rec, sort_keys=True, separators=(",", ":")) + "\n")
                try:
                    os.chmod(self.audit_path, 0o600)
                except OSError:
                    pass
            except Exception:
                # audit failures must never take down authentication
                pass
