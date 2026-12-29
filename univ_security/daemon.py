"""UNIV SECURITY facial authentication daemon (Unix socket, root)."""
from __future__ import annotations

import base64
import json
import os
import pwd
import signal
import socket
import socketserver
import struct
import sys
import threading
import time
from pathlib import Path

from . import __version__
from .auth import AuthEngine
from .config import EMERGENCY_RUN_MARKER, MODELS_DIR, SOCKET_PATH, Policy, RUN_DIR
from .gallery import Gallery
from .platforms import find_camera, get_illumination
from .vision import FaceEngine

MAX_LINE = 4 * 1024 * 1024  # enrollment payloads contain 12+ embeddings (~130 KB JSON)
GREETER_USERS = {"plasmalogin", "sddm", "gdm", "lightdm", "greeter", "display-manager"}


def _peer_uid(sock: socket.socket) -> tuple[int, int, int]:
    try:
        creds = sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
        pid, uid, gid = struct.unpack("3i", creds)
        return pid, uid, gid
    except Exception:
        return -1, -1, -1


def _uid_name(uid: int) -> str:
    try:
        return pwd.getpwuid(uid).pw_name
    except Exception:
        return str(uid)


def _user_uid(username: str) -> int | None:
    try:
        return pwd.getpwnam(username).pw_uid
    except Exception:
        return None


class LumenState:
    def __init__(self, policy: Policy | None = None):
        self.policy = policy or Policy()
        self.models_dir = MODELS_DIR
        self.gallery = Gallery(policy=self.policy)
        self.engine = FaceEngine(self.models_dir)
        self.auth = AuthEngine(self.engine, self.gallery, self.policy)
        self.started = time.time()
        self.lock = threading.Lock()


class Handler(socketserver.StreamRequestHandler):
    server: "AuthServer"

    def handle(self) -> None:
        try:
            self.connection.settimeout(15.0)
            # Read until newline (not StreamRequestHandler.readline: large payloads)
            buf = b""
            while b"\n" not in buf and len(buf) < MAX_LINE:
                chunk = self.connection.recv(65536)
                if not chunk:
                    break
                buf += chunk
            if not buf.strip():
                return
            line = buf.split(b"\n", 1)[0]
            try:
                req = json.loads(line.decode("utf-8", errors="replace"))
            except Exception:
                self._send({"ok": False, "status": "bad_request", "message": "invalid JSON"})
                return
            if not isinstance(req, dict):
                self._send({"ok": False, "status": "bad_request", "message": "invalid request"})
                return
            pid, uid, gid = _peer_uid(self.connection)
            req["_peer_uid"] = uid
            req["_peer_name"] = _uid_name(uid) if uid >= 0 else "unknown"
            try:
                resp = self.server.dispatch(req)
            except Exception as exc:  # never crash the daemon
                resp = {"ok": False, "status": "internal_error", "message": str(exc)[:200]}
            self._send(resp)
        except (BrokenPipeError, ConnectionResetError, socket.timeout, OSError):
            pass

    def _send(self, obj: dict) -> None:
        data = (json.dumps(obj, separators=(",", ":")) + "\n").encode("utf-8")
        try:
            self.wfile.write(data)
            self.wfile.flush()
        except OSError:
            pass


class AuthServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, socket_path: Path, state: LumenState):
        self.socket_path = Path(socket_path)
        self.state = state
        # ensure old socket is gone
        if self.socket_path.exists():
            try:
                self.socket_path.unlink()
            except OSError:
                pass
        super().__init__(str(self.socket_path), Handler)
        try:
            os.chmod(self.socket_path, 0o666)
            os.chmod(self.socket_path.parent, 0o755)
        except OSError:
            pass

    def dispatch(self, req: dict) -> dict:
        cmd = str(req.get("cmd", ""))
        uid = int(req.get("_peer_uid", -1))
        peer = req.get("_peer_name", "unknown")
        st = self.state
        disabled = (EMERGENCY_RUN_MARKER.exists() or (RUN_DIR / "disabled").exists()
                    or (st.gallery.data_dir / "EMERGENCY_OFF").exists())
        if cmd == "ping":
            return {"ok": True, "status": "pong", "version": __version__, "pid": os.getpid(),
                    "uptime_s": round(time.time() - st.started, 1), "disabled": bool(disabled)}
        if cmd == "status":
            return {
                "ok": True, "version": __version__,
                "models_dir": str(st.models_dir),
                "socket": str(self.socket_path),
                "camera": find_camera(),
                "illumination": bool(get_illumination().available()),
                "users": st.gallery.list_users(),
                "match_threshold": st.policy.match_threshold,
                "liveness_threshold": st.policy.liveness_threshold,
                "mesh_model": bool(getattr(st.engine, "mesh_engine", None) is not None),
                "mesh_max_dist": st.policy.mesh_max_dist,
                "emergency_disabled": bool(disabled),
                "uptime_s": round(time.time() - st.started, 1),
            }
        if disabled and cmd not in ("stop", "status", "ping", "list"):
            return {"ok": False, "status": "disabled",
                    "message": "Facial Scan is disabled by the emergency switch. Enter your password."}
        if cmd == "list":
            return {"ok": True, "users": st.gallery.list_users()}
        if cmd == "user_status":
            user = str(req.get("user", ""))
            target_uid = _user_uid(user)
            if not (uid == 0 or (target_uid is not None and uid == target_uid) or peer in GREETER_USERS):
                return {"ok": False, "status": "forbidden", "message": "not authorized"}
            try:
                g = st.gallery.load(user)
            except Exception as exc:
                return {"ok": False, "status": "error", "message": str(exc)}
            if not g:
                return {"ok": True, "enrolled": False, "user": user, "anchors": 0, "adaptive": 0,
                        "conditions": {}, "max_adaptive": st.policy.max_adaptive_slots,
                        "adaptive_interval_h": st.policy.adaptive_interval_hours,
                        "match_threshold": st.policy.match_threshold,
                        "liveness_threshold": st.policy.liveness_threshold,
                        "geometry_anchors": 0, "geometry_guard": False,
                        "mesh": {"present": False, "count": 0},
                        "mesh_max_dist": st.policy.mesh_max_dist}
            conds: dict[str, int] = {}
            geom_n = 0
            for a in g.get("anchors", []):
                c = str(a.get("condition", "plain"))
                conds[c] = conds.get(c, 0) + 1
                gv = a.get("geometry")
                if isinstance(gv, list) and len(gv) == 8:
                    geom_n += 1
            return {"ok": True, "enrolled": bool(g.get("anchors")), "user": user,
                    "anchors": len(g.get("anchors", [])),
                    "adaptive": len(g.get("adaptive", [])),
                    "conditions": conds,
                    "last_adaptive_ts": g.get("last_adaptive_ts"),
                    "max_adaptive": st.policy.max_adaptive_slots,
                    "adaptive_interval_h": st.policy.adaptive_interval_hours,
                    "match_threshold": st.policy.match_threshold,
                    "liveness_threshold": st.policy.liveness_threshold,
                    "geometry_anchors": geom_n,
                    "geometry_guard": geom_n > 0,
                    "mesh": st.gallery.mesh_metadata(user),
                    "mesh_max_dist": st.policy.mesh_max_dist}
        if cmd in ("authenticate", "verify"):
            user = str(req.get("user", ""))
            if not user:
                return {"ok": False, "status": "bad_request", "message": "user required"}
            # authorization: root, the user themselves, or a login greeter
            target_uid = _user_uid(user)
            allowed = uid == 0 or (target_uid is not None and uid == target_uid) or peer in GREETER_USERS
            if not allowed:
                return {"ok": False, "status": "forbidden", "message": "peer not authorized"}
            service = str(req.get("service", "cli"))[:32]
            timeout_ms = req.get("timeout_ms")
            try:
                timeout_ms = int(timeout_ms) if timeout_ms is not None else None
            except (TypeError, ValueError):
                timeout_ms = None
            resp = st.auth.authenticate(user, service=service, timeout_ms=timeout_ms)
            resp["service"] = service
            return resp
        if cmd == "enroll":
            user = str(req.get("user", ""))
            target_uid = _user_uid(user)
            if not (uid == 0 or (target_uid is not None and uid == target_uid)):
                return {"ok": False, "status": "forbidden", "message": "enroll not authorized"}
            condition = str(req.get("condition", "plain"))[:32]
            append = bool(req.get("append", False))
            simulate = bool(req.get("simulate", True))
            try:
                duration = float(req.get("duration_s", 3.0))
            except (TypeError, ValueError):
                duration = 3.0
            duration = max(1.0, min(8.0, duration))
            return st.auth.enroll(user, condition=condition, append=append,
                                  duration_s=duration, simulate=simulate)
        if cmd == "save_enroll":
            # Enrollment computed by the user-facing GUI wizard (self-service).
            import math as _math
            user = str(req.get("user", ""))
            target_uid = _user_uid(user)
            if not (uid == 0 or (target_uid is not None and uid == target_uid)):
                return {"ok": False, "status": "forbidden", "message": "enroll not authorized"}
            records = req.get("records")
            if not isinstance(records, list) or not records or len(records) > 40:
                return {"ok": False, "status": "bad_request", "message": "invalid records"}
            clean = []
            meshes: list = []
            textures: list = []
            for r in records:
                if not isinstance(r, dict):
                    return {"ok": False, "status": "bad_request", "message": "invalid record"}
                emb = r.get("embedding")
                if not isinstance(emb, list) or len(emb) != 512:
                    return {"ok": False, "status": "bad_request", "message": "embedding must be 512-d"}
                try:
                    vals = [float(x) for x in emb]
                except (TypeError, ValueError):
                    return {"ok": False, "status": "bad_request", "message": "bad embedding value"}
                if not all(_math.isfinite(v) for v in vals):
                    return {"ok": False, "status": "bad_request", "message": "non-finite embedding"}
                n = sum(v * v for v in vals) ** 0.5
                if n < 0.5:
                    return {"ok": False, "status": "bad_request", "message": "zero embedding"}
                rec = {
                    "embedding": [v / n for v in vals],
                    "condition": str(r.get("condition", "plain"))[:32],
                    "source": str(r.get("source", "gui_real"))[:32],
                }
                geom = r.get("geometry")
                if isinstance(geom, list) and len(geom) == 8:
                    try:
                        gvals = [float(x) for x in geom]
                        if all(_math.isfinite(x) for x in gvals):
                            rec["geometry"] = gvals
                    except (TypeError, ValueError):
                        pass
                mesh = r.get("mesh")
                if isinstance(mesh, list):
                    # canonical 468x3 mesh (or flat 1404); encrypted at rest
                    try:
                        import numpy as _np
                        arr = _np.asarray(mesh, dtype=_np.float32)
                        if arr.size == 468 * 3 and _np.all(_np.isfinite(arr)):
                            meshes.append(arr.reshape(468, 3))
                            tex = r.get("texture")
                            if isinstance(tex, list):
                                tv = _np.asarray(tex, dtype=_np.float32).reshape(-1)
                                textures.append(tv[:1024].tolist() if tv.size and _np.all(_np.isfinite(tv)) else [])
                            else:
                                textures.append([])
                    except Exception:
                        pass
                clean.append(rec)
            condition = str(req.get("condition", "plain"))[:32]
            append = bool(req.get("append", False))
            try:
                g = st.gallery.enroll(user, clean, append=append, condition=condition)
                if meshes:
                    st.gallery.attach_mesh_packet(user, meshes, textures=textures, append=append)
                    g = st.gallery.load(user) or g
                elif not append:
                    st.gallery.clear_mesh_packet(user)
            except Exception as exc:
                return {"ok": False, "status": "enroll_failed", "message": str(exc)}
            st.auth._clear_failures(user)
            real = sum(1 for r in clean if r["source"].endswith("real"))
            sim = len(clean) - real
            meta = st.gallery.mesh_metadata(user)
            return {"ok": True, "status": "enrolled", "user": user,
                    "real": real, "simulated": sim, "records": len(clean),
                    "anchors": len(g.get("anchors", [])),
                    "adaptive": len(g.get("adaptive", [])),
                    "meshes": meta.get("count", 0),
                    "geometry_anchors": st.gallery.geometry_anchor_count(user),
                    "condition": condition,
                    "message": (f"Facial Scan enrolled ({real} live lighting views + {sim} simulated, "
                                f"{meta.get('count', 0)} 3D meshes encrypted).")}
        if cmd == "get_policy":
            user = str(req.get("user", ""))
            target_uid = _user_uid(user)
            if not (uid == 0 or (target_uid is not None and uid == target_uid)):
                return {"ok": False, "status": "forbidden", "message": "not authorized"}
            default = {"face_enabled": True, "unlock_delay_ms": 0}
            try:
                g = st.gallery.load(user) or {}
                pol = dict(default); pol.update(g.get("policy") or {})
            except Exception:
                pol = default
            return {"ok": True, "policy": pol}
        if cmd == "set_policy":
            user = str(req.get("user", ""))
            target_uid = _user_uid(user)
            if not (uid == 0 or (target_uid is not None and uid == target_uid)):
                return {"ok": False, "status": "forbidden", "message": "not authorized"}
            try:
                g = st.gallery.load(user)
                if not g:
                    return {"ok": False, "status": "not_enrolled", "message": "Set up Facial Scan first."}
                pol = dict(g.get("policy") or {})
                if "face_enabled" in req:
                    pol["face_enabled"] = bool(req["face_enabled"])
                if "unlock_delay_ms" in req:
                    try:
                        pol["unlock_delay_ms"] = max(0, min(1500, int(req["unlock_delay_ms"])))
                    except (TypeError, ValueError):
                        pass
                g["policy"] = pol
                st.gallery.save(user, g)
                st.gallery.audit({"event": "policy_update", "user": user, "policy": pol})
                return {"ok": True, "policy": pol}
            except Exception as exc:
                return {"ok": False, "status": "error", "message": str(exc)}
        if cmd == "test_frame":
            # Light Lab: score one JPEG frame with the real recognition pipeline
            # without opening the camera (advanced: no adaptive update, no rate limit).
            user = str(req.get("user", ""))
            target_uid = _user_uid(user)
            if not (uid == 0 or (target_uid is not None and uid == target_uid) or peer in GREETER_USERS):
                return {"ok": False, "status": "forbidden", "message": "not authorized"}
            import cv2
            import numpy as np
            from .vision import landmark_geometry, select_primary_face
            b64 = req.get("image_b64")
            if not isinstance(b64, str) or len(b64) > 3_000_000:
                return {"ok": False, "status": "bad_request", "message": "image_b64 required"}
            try:
                raw = base64.b64decode(b64.split(",")[-1], validate=False)
                arr = np.frombuffer(raw, dtype=np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            except Exception as exc:
                return {"ok": False, "status": "bad_request", "message": f"bad image: {exc}"}
            if frame is None:
                return {"ok": False, "status": "bad_request", "message": "could not decode image"}
            try:
                gallery = st.gallery.load(user)
            except Exception:
                gallery = None
            if not gallery or not gallery.get("anchors"):
                return {"ok": True, "face_found": False, "status": "not_enrolled",
                        "message": "Facial Scan is not enrolled for this account."}
            from .light_edit import relight_face
            from .mesh import best_mesh_distance, best_texture_similarity
            try:
                mesh_packet = st.gallery.load_mesh_packet(user)
                mesh_textures = st.gallery.load_texture_packet(user) if mesh_packet else []
            except Exception:
                mesh_packet, mesh_textures = None, []
            work, dets, det_method = st.engine.detect_best(frame, thorough=True)
            det = select_primary_face(dets, work.shape[1], work.shape[0]) if dets else None
            if det is None:
                return {"ok": True, "face_found": False, "status": "no_face",
                        "message": "No usable face detected at the current settings (too dark, too bright, off-centre or too far/close).",
                        "raw_faces": len(dets)}
            q0 = st.engine.face_quality(work, det)
            raw_luma = float(q0.get("luma", 0.0))
            fill = {}
            if raw_luma < 125.0:
                work, fill = relight_face(work, (det.x, det.y, det.w, det.h),
                                          target_luma=108.0, max_gain=3.2)
            q = st.engine.face_quality(work, det)
            views, _fill2, _q2, cinfo = st.engine.embedding_views(work, det, relight=False)
            probs = st.engine.liveness_probs(work, (det.x, det.y, det.w, det.h))
            real = float(probs[1])
            geom = landmark_geometry(det.landmarks)
            geom_dist = st.gallery.geometry_distance(gallery, geom)
            best = None
            view_scores = {}
            for tag, _aligned, emb_v in views:
                m_v = st.gallery.match(gallery, emb_v)
                view_scores[tag] = round(float(m_v["sim"]), 4)
                if best is None or m_v["sim"] > best[0]["sim"]:
                    best = (m_v, tag)
            if best is None:
                return {"ok": True, "face_found": False, "status": "no_face",
                        "message": "Face found but embedding failed."}
            m, best_view = best
            geom_ok = geom_dist is None or geom_dist <= st.policy.geometry_max_dist
            mesh_dist = None
            mesh_ok = True
            tex_sim = None
            if mesh_packet:
                live_mesh = st.engine.face_mesh(work, det)
                if live_mesh is not None:
                    mesh_dist = best_mesh_distance(mesh_packet, live_mesh[1])
                    mesh_ok = mesh_dist is not None and mesh_dist <= st.policy.mesh_max_dist
                if mesh_textures:
                    try:
                        query_tex = st.engine.face_texture(views[0][1])
                        tex_sim = best_texture_similarity(mesh_textures, query_tex)
                    except Exception:
                        tex_sim = None
            verified = (m["sim"] >= st.policy.match_threshold and
                        real >= st.policy.liveness_threshold and geom_ok and mesh_ok)
            return {
                "ok": True, "face_found": True, "verified": bool(verified),
                "score": round(float(m["sim"]), 4),
                "threshold": st.policy.match_threshold,
                "anchor_max": round(float(m["anchor_max"]), 4),
                "best_view": best_view,
                "view_scores": view_scores,
                "color_cast": cinfo.get("cast"),
                "color_norm": bool(cinfo.get("applied")),
                "geometry_dist": None if geom_dist is None else round(float(geom_dist), 4),
                "geometry_max": st.policy.geometry_max_dist,
                "mesh_dist": None if mesh_dist is None else round(float(mesh_dist), 4),
                "mesh_max": st.policy.mesh_max_dist,
                "mesh_enrolled": bool(mesh_packet),
                "mesh_ok": bool(mesh_ok),
                "mesh_points": 468 if mesh_packet else 0,
                "texture_similarity": None if tex_sim is None else round(float(tex_sim), 4),
                "textures_enrolled": len(mesh_textures),
                "face_luma": round(float(q.get("luma", 0)), 1),
                "raw_face_luma": round(raw_luma, 1),
                "fill": fill,
                "detect_method": det_method,
                "face_size": int(q.get("size", 0)),
                "liveness_real": round(real, 4),
                "liveness_threshold": st.policy.liveness_threshold,
                "status": "match" if verified else "no_match",
                "message": "Recognition verified" if verified else (
                    "Geometry mismatch" if not geom_ok else (
                        "3D mesh mismatch" if not mesh_ok else (
                            "Liveness failed" if real < st.policy.liveness_threshold else
                            "Embedding similarity below threshold"))),
            }
        if cmd == "save_light_profile":
            prof = req.get("profile")
            if not isinstance(prof, dict):
                return {"ok": False, "status": "bad_request", "message": "profile required"}
            user = str(prof.get("user", ""))
            target_uid = _user_uid(user)
            if not (uid == 0 or (target_uid is not None and uid == target_uid)):
                return {"ok": False, "status": "forbidden", "message": "not authorized"}
            clean = {}
            for k in ("timestamp", "label", "light_class", "user"):
                clean[k] = str(prof.get(k, ""))[:80]
            for k in ("epoch", "mean", "center", "p95", "clipped", "face_luma"):
                try:
                    clean[k] = None if prof.get(k) is None else float(prof.get(k))
                except (TypeError, ValueError):
                    clean[k] = None
            for k in ("face_size", "exposure", "gain", "brightness", "contrast"):
                try:
                    clean[k] = int(prof.get(k, 0))
                except (TypeError, ValueError):
                    clean[k] = 0
            if prof.get("local_edits"):
                from .light_edit import sanitize_edits
                clean["local_edits"] = sanitize_edits(prof.get("local_edits"))
            if clean.get("face_luma") is None:
                return {"ok": False, "status": "rejected",
                        "message": "profile rejected: no face was detected (not saved to engine)"}
            if clean["label"].startswith("auto-step"):
                return {"ok": False, "status": "rejected",
                        "message": "profile rejected: intermediate auto-tune step"}
            path = st.gallery.data_dir / "light_lab.json"
            data = {"profiles": []}
            try:
                if path.exists():
                    loaded = json.loads(path.read_text())
                    if isinstance(loaded, dict) and isinstance(loaded.get("profiles"), list):
                        data = loaded
            except Exception:
                data = {"profiles": []}
            data["profiles"].append(clean)
            data["profiles"] = data["profiles"][-400:]
            try:
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(data, separators=(",", ":")))
                os.chmod(tmp, 0o600)
                os.replace(tmp, path)
                st.gallery.audit({"event": "save_light_profile", "user": user,
                                  "label": clean["label"], "light_class": clean["light_class"],
                                  "exposure": clean["exposure"], "gain": clean["gain"]})
            except Exception as exc:
                return {"ok": False, "status": "error", "message": str(exc)}
            return {"ok": True, "saved": len(data["profiles"])}
        if cmd == "list_light_profiles":
            path = st.gallery.data_dir / "light_lab.json"
            try:
                data = json.loads(path.read_text()) if path.exists() else {"profiles": []}
            except Exception:
                data = {"profiles": []}
            user = req.get("user")
            profs = data.get("profiles", [])
            if user:
                profs = [p for p in profs if p.get("user") == user]
            return {"ok": True, "profiles": profs[-200:]}
        if cmd == "delete":

            user = str(req.get("user", ""))
            target_uid = _user_uid(user)
            if not (uid == 0 or (target_uid is not None and uid == target_uid)):
                return {"ok": False, "status": "forbidden", "message": "delete not authorized"}
            try:
                removed = st.gallery.delete(user)
            except Exception as exc:
                return {"ok": False, "status": "error", "message": str(exc)}
            return {"ok": removed, "status": "deleted" if removed else "not_found", "user": user}
        if cmd == "stop":
            if uid != 0:
                return {"ok": False, "status": "forbidden"}
            threading.Thread(target=self.shutdown, daemon=True).start()
            return {"ok": True, "status": "stopping"}
        return {"ok": False, "status": "bad_request", "message": f"unknown command: {cmd}"}

    def server_close(self) -> None:
        try:
            super().server_close()
        finally:
            if self.socket_path.exists():
                try:
                    self.socket_path.unlink()
                except OSError:
                    pass


def serve(socket_path: Path | None = None) -> int:
    path = Path(socket_path or SOCKET_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path.parent, 0o755)
    except OSError:
        pass
    state = LumenState()
    server = AuthServer(path, state)

    def _term(signum, frame):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _term)
    signal.signal(signal.SIGINT, _term)
    print(f"univ-security daemon {__version__} listening on {path} (user={os.geteuid()})", flush=True)
    try:
        server.serve_forever(poll_interval=0.2)
    finally:
        server.server_close()
    return 0
