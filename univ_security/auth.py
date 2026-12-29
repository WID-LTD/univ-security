"""Authentication and enrollment logic for Facial Scan."""
from __future__ import annotations

import threading
import time
from typing import Callable

import numpy as np

from .capture import capture_frames, enroll_capture
from .config import Policy
from .gallery import Gallery, GalleryError
from .light_edit import gamma_lift, relight_face
from .platforms import Camera, IlluminationLease, get_illumination
from .vision import FaceEngine, cosine, geometry_distance, landmark_geometry, select_primary_face

MESSAGES = {
    "verified": "Facial Scan verified.",
    "disabled": "Facial Scan is turned off in settings. Enter your password.",
    "not_enrolled": "Facial Scan is not set up for this account. Enter your password.",
    "rate_limited": "Too many facial scan attempts. Enter your password.",
    "camera_error": "Facial Scan unavailable (camera). Enter your password.",
    "no_frame": "Camera returned no frames. Enter your password.",
    "too_dark": "Too dark for Facial Scan. Enter your password.",
    "no_face": "Face not detected. Enter your password.",
    "liveness_failed": "Facial Scan could not confirm a live face. Enter your password.",
    "not_recognized": "Face not recognized. Enter your password.",
    "timeout": "Facial Scan timed out. Enter your password.",
}


class AuthEngine:
    def __init__(self, engine: FaceEngine, gallery: Gallery, policy: Policy | None = None,
                 camera_factory: Callable[[], Camera] = Camera,
                 illumination_factory: Callable[[], object] = get_illumination):
        self.engine = engine
        self.gallery = gallery
        self.policy = policy or gallery.policy
        self.camera_factory = camera_factory
        self.illumination = illumination_factory()
        self._lock = threading.RLock()
        self._failures: dict[str, list[float]] = {}
        self._paused_until: dict[str, float] = {}

    # -- rate limiting ----------------------------------------------------
    def _rate_limited(self, user: str, now: float) -> float | None:
        until = self._paused_until.get(user, 0.0)
        if until > now:
            return until - now
        return None

    def _record_failure(self, user: str, now: float) -> None:
        p = self.policy
        lst = [t for t in self._failures.get(user, []) if now - t <= p.failure_window_s]
        lst.append(now)
        self._failures[user] = lst
        if len(lst) >= p.max_face_failures:
            self._paused_until[user] = now + p.rate_limit_pause_s

    def _clear_failures(self, user: str) -> None:
        self._failures.pop(user, None)
        self._paused_until.pop(user, None)

    def _result(self, user: str, ok: bool, status: str, **extra) -> dict:
        r = {
            "ok": bool(ok),
            "status": status,
            "message": MESSAGES.get(status, "Facial Scan failed. Enter your password."),
            "user": user,
        }
        r.update(extra)
        return r

    # -- enroll -----------------------------------------------------------
    def enroll(self, user: str, condition: str = "plain", append: bool = False,
               duration_s: float = 3.0, simulate: bool = True,
               max_real: int = 5) -> dict:
        t0 = time.monotonic()
        with self._lock:
            cam = self.camera_factory()
            try:
                with cam:
                    frames = enroll_capture(cam, self.illumination, duration_s=duration_s)
            except Exception as exc:
                return self._result(user, False, "camera_error", detail=str(exc))
            candidates: list[tuple[float, np.ndarray, object]] = []
            for fr in frames:
                work, dets, _method = self.engine.detect_best(fr, thorough=False)
                if not dets:
                    continue
                det = select_primary_face(dets, work.shape[1], work.shape[0])
                if det is None:
                    continue
                q = self.engine.face_quality(work, det)
                if not q["ok"] or q["size"] < self.policy.min_face_px * 1.2:
                    continue
                if q["luma"] < 18 or q["sharpness"] < 5.0:
                    continue
                candidates.append((q["sharpness"], work, det))
            if not candidates:
                return self._result(user, False, "no_face",
                                    detail=f"captured {len(frames)} frames, no usable face")
            candidates.sort(key=lambda x: x[0], reverse=True)
            # pick up to max_real frames, preferring sharp frames spread across the burst
            chosen = candidates[: max_real]
            records: list[dict] = []
            best_aligned = None
            real_embs: list[np.ndarray] = []
            geom_best = None
            meshes: list[np.ndarray] = []
            textures: list[list[float]] = []
            color_casts: list[float] = []
            for sharp, fr, det in chosen:
                geom = landmark_geometry(det.landmarks)
                if geom_best is None:
                    geom_best = geom
                views, _fill, _q, cinfo = self.engine.embedding_views(fr, det)
                if cinfo.get("cast") is not None:
                    color_casts.append(float(cinfo.get("cast", 1.0)))
                for tag, aligned, emb in views:
                    if tag == "raw" and best_aligned is None:
                        best_aligned = aligned
                    real_embs.append(emb)
                    cond = condition if tag == "raw" else f"{condition}+{tag}"
                    records.append({"embedding": emb.tolist(), "condition": cond[:32],
                                    "source": "enroll_real", "geometry": geom.tolist()})
                mesh = self.engine.face_mesh(fr, det)
                if mesh is not None:
                    meshes.append(mesh[1])
                    try:
                        textures.append(self.engine.face_texture(self.engine.align(fr, det.landmarks)))
                    except Exception:
                        textures.append([])
            sim_count = 0
            if simulate and best_aligned is not None:
                for tag, var in self.engine.simulate_variants(best_aligned):
                    emb = self.engine.embed(var)
                    rec = {"embedding": emb.tolist(), "condition": tag, "source": "enroll_sim"}
                    if geom_best is not None:
                        rec["geometry"] = geom_best.tolist()
                    records.append(rec)
                    sim_count += 1
            try:
                g = self.gallery.enroll(user, records, append=append, condition=condition)
            except GalleryError as exc:
                return self._result(user, False, "enroll_failed", detail=str(exc))
            try:
                if meshes:
                    self.gallery.attach_mesh_packet(user, meshes, textures=textures, append=append)
                    g = self.gallery.load(user) or g
                elif not append:
                    self.gallery.clear_mesh_packet(user)
            except Exception:
                pass
            self._clear_failures(user)
            mesh_count = len(meshes)
            return self._result(
                user, True, "enrolled",
                message=(f"Facial Scan enrolled ({len(real_embs)} real lighting views + {sim_count} "
                         f"simulated templates, {mesh_count} live 3D meshes)."),
                real=len(real_embs), simulated=sim_count,
                anchors=len(g["anchors"]), adaptive=len(g.get("adaptive", [])),
                meshes=mesh_count,
                live_mesh=bool(mesh_count),
                geometry=bool(geom_best is not None),
                duration_ms=round((time.monotonic() - t0) * 1000, 1),
                condition=condition,
            )

    # -- authenticate -----------------------------------------------------
    def authenticate(self, user: str, service: str = "unknown", timeout_ms: int | None = None) -> dict:
        t0 = time.monotonic()
        is_lock = service.startswith("kde-")
        if timeout_ms:
            if is_lock:
                max_s = max(0.5, min(12.0, timeout_ms / 1000.0))
            else:
                max_s = min(self.policy.attempt_timeout_s, max(0.4, timeout_ms / 1000.0))
        else:
            max_s = 8.0 if is_lock else self.policy.attempt_timeout_s
        deadline = t0 + max_s

        with self._lock:
            from .config import EMERGENCY_RUN_MARKER, RUN_DIR
            if (EMERGENCY_RUN_MARKER.exists() or (RUN_DIR / "disabled").exists()
                    or (self.gallery.data_dir / "EMERGENCY_OFF").exists()):
                self.gallery.audit({"event": "authenticate", "user": user, "service": service,
                                    "ok": False, "status": "disabled"})
                return self._result(user, False, "disabled",
                                    message="Facial Scan is disabled by the emergency switch. Enter your password.")
            now = time.monotonic()
            pause = self._rate_limited(user, now)
            if pause is not None:
                self.gallery.audit({"event": "authenticate", "user": user, "service": service,
                                    "ok": False, "status": "rate_limited"})
                return self._result(user, False, "rate_limited", retry_after_s=round(pause, 1))
            try:
                gallery = self.gallery.load(user)
            except GalleryError:
                gallery = None
            if not gallery or not gallery.get("anchors"):
                return self._result(user, False, "not_enrolled")
            user_policy = gallery.get("policy") or {}
            if user_policy.get("face_enabled") is False:
                return self._result(user, False, "disabled")

            # Encrypted dense-mesh packet (optional until re-enrolled). Loaded once
            # per attempt; when present it acts as a secondary 3D shape guard.
            try:
                mesh_packet = self.gallery.load_mesh_packet(user)
            except Exception:
                mesh_packet = None
            mesh_enrolled = bool(mesh_packet)

            timings: dict = {"cycles": 0, "frames": 0, "capture_ms": 0.0, "infer_ms": 0.0}
            best_fail = "no_face"
            liveness_blocked = False
            max_sim = -1.0
            best_meta = None
            saw_face = False
            saw_noisy_dark = False
            geometry_blocked = False
            mesh_blocked = False
            mode = "normal"
            infer_ms = 0.0

            try:
                cam = self.camera_factory()
                cam.open()
            except Exception as exc:
                self.gallery.audit({"event": "authenticate", "user": user, "service": service,
                                    "ok": False, "status": "camera_error"})
                return self._result(user, False, "camera_error", detail=str(exc))

            boost_lease = IlluminationLease(self.illumination)
            boosted = False
            try:
                # One-shot for normal services; for KDE lock-screen biometric slots keep
                # scanning internally (retry cycles) until the budget is spent.
                while True:
                    cycle_deadline = deadline if not is_lock else min(deadline, time.monotonic() + 2.2)
                    try:
                        cap = capture_frames(cam, self.illumination, cycle_deadline, user=user,
                                             profiles_path=self.gallery.data_dir / "light_lab.json",
                                             boost_session=boost_lease)
                        if cap.boost.get("changed"):
                            boosted = True
                    except Exception as exc:
                        if not is_lock:
                            self.gallery.audit({"event": "authenticate", "user": user,
                                                "service": service, "ok": False, "status": "camera_error"})
                            return self._result(user, False, "camera_error", detail=str(exc))
                        break
                    timings["cycles"] += 1
                    timings["capture_ms"] = round(timings["capture_ms"] + cap.capture_ms, 1)
                    timings["frames"] += len(cap.frames)
                    if not cap.frames:
                        if not is_lock:
                            break
                        if time.monotonic() >= deadline - 0.15:
                            break
                        time.sleep(0.05)
                        continue
                    mode = cap.mode

                    for i, frame in enumerate(cap.frames):
                        if time.monotonic() >= deadline and i > 0:
                            if best_fail == "no_face":
                                best_fail = "timeout"
                            break
                        t_inf = time.monotonic()
                        try:
                            work_frame, dets, _det_method = self.engine.detect_best(frame, thorough=True)
                        except Exception:
                            continue
                        if not dets:
                            continue
                        det = select_primary_face(dets, work_frame.shape[1], work_frame.shape[0])
                        if det is None:
                            continue
                        q = self.engine.face_quality(work_frame, det)
                        if q["size"] < self.policy.min_face_px:
                            continue
                        min_sharp = 3.0 if mode in ("dark", "backlit") else 6.0
                        if q["sharpness"] < min_sharp:
                            continue
                        min_luma = 6.0 if mode in ("dark", "backlit") else 12.0
                        if q["luma"] < min_luma:
                            saw_noisy_dark = True
                            continue
                        saw_face = True
                        # Low-light rescue: lift shadows first (gamma) so the face
                        # pixels are no longer crushed near black, then apply the
                        # virtual fill light with a larger gain cap on very dim faces.
                        relit = False
                        fill_info = {}
                        if q["luma"] < 125.0:
                            try:
                                if q["luma"] < 46.0:
                                    gamma = 0.56 if q["luma"] < 24.0 else 0.72
                                    work_frame = gamma_lift(work_frame, gamma)
                                    fill_info = {"applied": True, "gamma": gamma, "stage": "shadow_lift"}
                                    q = self.engine.face_quality(work_frame, det)
                                gain_cap = 6.0 if q["luma"] < 52.0 else 3.2
                                work_frame, rfill = relight_face(
                                    work_frame, (det.x, det.y, det.w, det.h),
                                    target_luma=108.0, max_gain=gain_cap)
                                if rfill.get("applied"):
                                    fill_info = {**fill_info, **rfill}
                                    relit = True
                                q = self.engine.face_quality(work_frame, det)
                            except Exception:
                                pass
                        try:
                            views, _fill2, _q2, cinfo = self.engine.embedding_views(
                                work_frame, det, relight=True)
                            probs = self.engine.liveness_probs(work_frame, (det.x, det.y, det.w, det.h))
                            geom = landmark_geometry(det.landmarks)
                            live_mesh = self.engine.face_mesh(work_frame, det) if mesh_enrolled else None
                        except Exception:
                            continue
                        infer_ms += (time.monotonic() - t_inf) * 1000.0
                        real = float(probs[1])
                        geom_dist = self.gallery.geometry_distance(gallery, geom)
                        if geom_dist is not None:
                            geom_limit = self.policy.geometry_max_dist
                            if mode in ("dark", "backlit"):
                                geom_limit = max(self.policy.geometry_max_dist, 0.30)
                            if geom_dist > geom_limit:
                                geometry_blocked = True
                                continue
                        mesh_dist = None
                        if mesh_enrolled and live_mesh is not None:
                            from .mesh import best_mesh_distance
                            mesh_dist = best_mesh_distance(mesh_packet, live_mesh[1])
                            if mesh_dist is not None:
                                mesh_limit = self.policy.mesh_max_dist
                                if mode in ("dark", "backlit"):
                                    mesh_limit = max(self.policy.mesh_max_dist, 0.55)
                                if mesh_dist > mesh_limit:
                                    mesh_blocked = True
                                    continue
                        # Try raw / relit / colour-normalised embeddings and keep the best.
                        best_view = None
                        for tag, _aligned, emb_v in views:
                            m_v = self.gallery.match(gallery, emb_v)
                            if best_view is None or m_v["sim"] > best_view[0]["sim"]:
                                best_view = (m_v, emb_v, tag)
                        if best_view is None:
                            continue
                        m, emb, view_tag = best_view
                        if m["sim"] > max_sim:
                            max_sim = m["sim"]
                            best_meta = {
                                "score": round(m["sim"], 4),
                                "anchor_max": round(m["anchor_max"], 4),
                                "adaptive_max": round(m["adaptive_max"], 4),
                                "best_source": m.get("source"),
                                "best_condition": m.get("condition"),
                                "best_view": view_tag,
                                "color_cast": cinfo.get("cast"),
                                "geometry_dist": None if geom_dist is None else round(geom_dist, 4),
                                "mesh_dist": None if mesh_dist is None else round(float(mesh_dist), 4),
                                "mesh_enrolled": mesh_enrolled,
                                "virtual_fill": relit,
                                "fill_info": fill_info,
                                "liveness": {"print": round(float(probs[0]), 4),
                                             "real": round(real, 4),
                                             "replay": round(float(probs[2]), 4)},
                                "face_size": q["size"], "sharpness": round(q["sharpness"], 1),
                            }
                        if m["sim"] >= self.policy.match_threshold:
                            # Dark/noisy frames can make MiniFASNet less reliable;
                            # lower the liveness bar in dark/backlit mode so a
                            # genuine face in poor light still unlocks.
                            live_thr = self.policy.liveness_threshold
                            if mode in ("dark", "backlit"):
                                live_thr = min(self.policy.liveness_threshold, 0.55)
                            if real >= live_thr:
                                adapt_reason = "not_attempted"
                                try:
                                    _, adapt_reason = self.gallery.maybe_adapt(user, gallery, emb, m)
                                except Exception:
                                    adapt_reason = "error"
                                try:
                                    delay_ms = int(user_policy.get("unlock_delay_ms", 0) or 0)
                                except (TypeError, ValueError):
                                    delay_ms = 0
                                if delay_ms > 0:
                                    time.sleep(min(delay_ms / 1000.0, max(0.0, deadline - time.monotonic())))
                                timings["infer_ms"] = round(infer_ms, 1)
                                timings["total_ms"] = round((time.monotonic() - t0) * 1000.0, 1)
                                self._clear_failures(user)
                                out = self._result(
                                    user, True, "verified", mode=mode,
                                    score=round(m["sim"], 4),
                                    anchor_max=round(m["anchor_max"], 4),
                                    adaptive_max=round(m["adaptive_max"], 4),
                                    liveness={"print": round(float(probs[0]), 4),
                                              "real": round(real, 4),
                                              "replay": round(float(probs[2]), 4)},
                                    adaptive=adapt_reason, timings_ms=timings,
                                    best_view=view_tag, color_cast=cinfo.get("cast"),
                                    mesh_dist=None if mesh_dist is None else round(float(mesh_dist), 4),
                                    mesh_enrolled=mesh_enrolled,
                                    illumination_boosted=boosted,
                                )
                                self.gallery.audit({"event": "authenticate", "user": user,
                                                    "service": service, "ok": True, "status": "verified",
                                                    "mode": mode, "score": out["score"],
                                                    "real": out["liveness"]["real"],
                                                    "best_view": view_tag,
                                                    "mesh_dist": out.get("mesh_dist"),
                                                    "adaptive": adapt_reason, "timings_ms": timings})
                                return out
                            else:
                                liveness_blocked = True
                                best_fail = "liveness_failed"
                        else:
                            if best_fail in ("no_face", "timeout"):
                                best_fail = "not_recognized"

                    if not is_lock or time.monotonic() >= deadline - 0.15:
                        break
                    # Lock slot: reset per-cycle status flags for the next look and try again.
            finally:
                try:
                    boost_lease.restore()
                except Exception:
                    pass
                try:
                    cam.close()
                except Exception:
                    pass

            timings["infer_ms"] = round(infer_ms, 1)
            timings["total_ms"] = round((time.monotonic() - t0) * 1000.0, 1)
            if not saw_face and not geometry_blocked and not mesh_blocked:
                status = "too_dark" if (saw_noisy_dark or mode == "dark") else "no_face"
            elif liveness_blocked:
                status = "liveness_failed"
            elif saw_face or geometry_blocked or mesh_blocked:
                status = "not_recognized"
            else:
                status = "no_face"
            if time.monotonic() >= deadline and status == "no_face":
                status = "timeout"

            judged = status in ("not_recognized", "liveness_failed")
            if judged:
                self._record_failure(user, time.monotonic())
            self.gallery.audit({
                "event": "authenticate", "user": user, "service": service,
                "ok": False, "status": status, "mode": mode,
                "score": round(max_sim, 4) if max_sim >= 0 else None,
                "timings_ms": timings,
            })
            return self._result(user, False, status, mode=mode,
                                timings_ms=timings, illumination_boosted=boosted,
                                **(best_meta or {}))
