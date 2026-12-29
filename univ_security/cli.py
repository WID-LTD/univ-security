"""Command line interface for UNIV SECURITY (Facial Scan + Print Scan)."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

from . import APP_NAME, __version__
from .config import MODELS_DIR, SOCKET_PATH, DATA_DIR, GALLERY_DIR, RUN_DIR, EMERGENCY_RUN_MARKER


def request(payload: dict, timeout: float = 30.0, socket_path: Path | None = None) -> dict:
    path = str(socket_path or SOCKET_PATH)
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        s.connect(path)
        s.sendall((json.dumps(payload) + "\n").encode())
        buf = b""
        while b"\n" not in buf:
            chunk = s.recv(65536)
            if not chunk:
                break
            buf += chunk
        if not buf.strip():
            return {"ok": False, "status": "no_response", "message": "daemon returned no data"}
        return json.loads(buf.split(b"\n", 1)[0].decode())
    finally:
        s.close()


def daemon_available(socket_path: Path | None = None) -> bool:
    try:
        return bool(request({"cmd": "ping"}, timeout=2.0, socket_path=socket_path).get("ok"))
    except Exception:
        return False


def _print_result(res: dict) -> None:
    print(json.dumps(res, indent=2, sort_keys=True))
    sys.exit(0 if res.get("ok") else 1)


def cmd_serve(args) -> None:
    from .daemon import serve
    sys.exit(serve(Path(args.socket) if args.socket else None))


def cmd_ping(args) -> None:
    _print_result(request({"cmd": "ping"}, timeout=3))


def cmd_status(args) -> None:
    _print_result(request({"cmd": "status"}, timeout=5))


def cmd_doctor(args) -> None:
    ok = True
    print(f"== {APP_NAME} doctor ==")
    # models
    for name in ("yunet.onnx", "arcface_mbf.onnx", "minifasnet_v2.onnx", "face_mesh.onnx"):
        p = Path(MODELS_DIR) / name
        state = "OK" if p.exists() and p.stat().st_size > 10000 else "MISSING"
        if state != "OK":
            ok = False
        print(f"model {name:20s} {state} {p}")
    # python deps
    for mod in ("cv2", "onnxruntime", "numpy", "cryptography"):
        try:
            m = __import__(mod)
            print(f"python {mod:20s} OK {getattr(m, '__version__', '')}")
        except Exception as e:
            ok = False
            print(f"python {mod:20s} MISSING {e}")
    # daemon
    try:
        pong = request({"cmd": "ping"}, timeout=2)
        print(f"daemon                 OK {pong.get('version')} pid={pong.get('pid')}")
    except Exception as e:
        ok = False
        print(f"daemon                 DOWN ({e})")
    # camera
    try:
        from .platforms import find_camera, get_illumination
        dev = find_camera()
        print(f"camera device          {dev}")
        ill = get_illumination()
        print(f"backlight               available={ill.available()} current={ill.get()} max={ill.max_brightness()}")
    except Exception as e:
        ok = False
        print(f"camera check           ERROR {e}")
    # fingerprint
    fp = shutil.which("fprintd-list")
    print(f"fprintd-list           {'OK' if fp else 'missing'}")
    if fp:
        try:
            r = subprocess.run(["fprintd-list", os.environ.get("USER", "")], capture_output=True, text=True, timeout=10)
            out = (r.stdout + r.stderr).strip().splitlines()
            print("fingerprint status     " + " | ".join(out[-2:])[:180])
        except Exception as e:
            print(f"fingerprint status     ERROR {e}")
    # PAM & KDE config
    for p in ("/etc/pam.d/kde-smartcard", "/usr/lib/security/pam_lumenid.so",
              "/usr/lib/pam.d/plasmalogin"):
        print(f"file {p:38s} {'OK' if Path(p).exists() else 'missing'}")
    if Path("/etc/pam.d/plasmalogin").exists():
        print("warning: /etc/pam.d/plasmalogin override exists; boot login may run biometrics before password")
    disabled_marker = EMERGENCY_RUN_MARKER
    if disabled_marker.exists() or (RUN_DIR / "disabled").exists() or (DATA_DIR / "EMERGENCY_OFF").exists():
        print("EMERGENCY OFF marker present — biometrics disabled, password-only mode active")
    kcfg = Path.home() / ".config/kscreenlockerrc"
    if kcfg.exists():
        txt = kcfg.read_text(errors="ignore")
        print(f"kscreenlockerrc Authenticators/Fingerprint: {'Fingerprint=true' in txt or 'true' in txt.lower()}")
    print("RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


def _require_daemon() -> None:
    if not daemon_available():
        print("UNIV SECURITY daemon is not running. Start it with: sudo systemctl start univ-security",
              file=sys.stderr)
        sys.exit(2)


def cmd_enroll(args) -> None:
    _require_daemon()
    print("Facial Scan enrollment — look at the camera and keep your face in view…", flush=True)
    time.sleep(0.4)
    res = request({"cmd": "enroll", "user": args.user, "condition": args.condition,
                   "append": args.append, "simulate": not args.no_simulate,
                   "duration_s": args.duration},
                  timeout=args.duration + 10)
    print(json.dumps(res, indent=2, sort_keys=True))
    sys.exit(0 if res.get("ok") else 1)


def cmd_verify(args) -> None:
    _require_daemon()
    res = request({"cmd": "verify", "user": args.user, "service": "cli",
                   "timeout_ms": int(args.timeout * 1000)}, timeout=args.timeout + 3)
    print(json.dumps(res, indent=2, sort_keys=True))
    sys.exit(0 if res.get("ok") else 1)


def cmd_list(args) -> None:
    _require_daemon()
    _print_result(request({"cmd": "list"}, timeout=5))


def cmd_delete(args) -> None:
    _require_daemon()
    if not args.yes and input(f"Delete Facial Scan templates for {args.user}? [y/N] ").lower() != "y":
        sys.exit(1)
    _print_result(request({"cmd": "delete", "user": args.user}, timeout=5))


def cmd_gui(args) -> None:
    from .gui import main as gui_main
    sys.exit(gui_main(["--wizard", args.wizard] if getattr(args, "wizard", None) else []))


def cmd_lab(args) -> None:
    from .lab import main as lab_main
    sys.exit(lab_main())


def cmd_face_status(args) -> None:
    user = args.user or os.environ.get("USER", "")
    try:
        res = request({"cmd": "user_status", "user": user}, timeout=5)
    except Exception as exc:
        print(f"Facial Scan daemon unavailable: {exc}")
        sys.exit(1)
    if not res.get("ok"):
        print(res.get("message", "Facial Scan status unavailable"))
        sys.exit(1)
    if not res.get("enrolled"):
        print("Facial Scan: not enrolled")
        sys.exit(0)
    conds = res.get("conditions", {})
    ct = ", ".join(f"{k}×{v}" for k, v in sorted(conds.items()))
    mesh = res.get("mesh") or {}
    mesh_txt = (f"{mesh.get('count', 0)} encrypted 3D meshes + dense texture packet"
                if mesh.get("present") else "NO 3D mesh packet")
    geom_txt = (f"geometry guard on ({res.get('geometry_anchors', 0)} anchors)"
                if res.get("geometry_guard") else "NO geometry guard")
    print(f"Facial Scan: enrolled — {res.get('anchors', 0)} anchors ({ct}); "
          f"adaptive memory {res.get('adaptive', 0)}/{res.get('max_adaptive', 0)}")
    print(f"3D/lighting: {mesh_txt}; {geom_txt}; raw+relit+colour-normalised views; "
          f"mesh max distance {res.get('mesh_max_dist')}")
    if not (mesh.get("present") and res.get("geometry_guard")):
        print("NOTE: re-enroll Facial Scan in Settings (or `sudo univ-security enroll`) "
              "to activate the dense 3D mesh/geometry guard for this account.")


def cmd_emergency_off(args) -> None:
    from .emergency import emergency_off
    try:
        res = emergency_off(args.reason or "manual emergency off")
    except Exception as exc:
        print(f"emergency-off failed: {exc}", file=sys.stderr)
        sys.exit(1)
    _print_result(res)


def cmd_emergency_on(args) -> None:
    from .emergency import emergency_on
    try:
        res = emergency_on()
    except Exception as exc:
        print(f"emergency-on failed: {exc}", file=sys.stderr)
        sys.exit(1)
    _print_result(res)


def cmd_fingerprint(args) -> None:
    sub = args.fp_cmd
    user = args.user or os.environ.get("USER", "")
    def run(cmd: list[str], timeout=None):
        print("+", " ".join(cmd), flush=True)
        try:
            r = subprocess.run(cmd, timeout=timeout)
            return r.returncode
        except FileNotFoundError:
            print("fprintd tools are not installed", file=sys.stderr)
            return 127
        except subprocess.TimeoutExpired:
            print("timed out waiting for fingerprint reader", file=sys.stderr)
            return 124
    if sub == "status":
        rc = run(["fprintd-list", user], timeout=15)
    elif sub == "enroll":
        rc = run(["fprintd-enroll"] + (["-f", args.finger] if args.finger else []) + [user])
    elif sub == "verify":
        rc = run(["fprintd-verify", user], timeout=60)
    elif sub == "delete":
        rc = run(["fprintd-delete", user], timeout=15)
    else:
        rc = 2
    sys.exit(rc)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="univ-security", description=f"{APP_NAME} — universal biometric authentication")
    p.add_argument("--version", action="version", version=f"{APP_NAME} {__version__}")
    sub = p.add_subparsers(dest="cmd")

    s = sub.add_parser("serve", help="run the authentication daemon (root)")
    s.add_argument("--socket")
    s.set_defaults(func=cmd_serve)

    for name, fn in (("ping", cmd_ping), ("status", cmd_status), ("doctor", cmd_doctor), ("list", cmd_list)):
        s = sub.add_parser(name)
        s.set_defaults(func=fn)

    s = sub.add_parser("enroll", help="enroll your face (Facial Scan)")
    s.add_argument("--user", default=os.environ.get("USER", ""))
    s.add_argument("--condition", default="plain", help="plain|glasses|mask|glasses+mask")
    s.add_argument("--append", action="store_true", help="append to existing templates")
    s.add_argument("--no-simulate", action="store_true")
    s.add_argument("--duration", type=float, default=3.0)
    s.set_defaults(func=cmd_enroll)

    s = sub.add_parser("verify", aliases=["authenticate"], help="test Facial Scan")
    s.add_argument("--user", default=os.environ.get("USER", ""))
    s.add_argument("--timeout", type=float, default=2.5)
    s.set_defaults(func=cmd_verify)

    s = sub.add_parser("delete", help="delete Facial Scan templates")
    s.add_argument("--user", default=os.environ.get("USER", ""))
    s.add_argument("--yes", action="store_true")
    s.set_defaults(func=cmd_delete)

    s = sub.add_parser("gui", help="open the UNIV SECURITY management app")
    s.add_argument("--wizard", choices=["face", "glasses", "mask", "fingerprint"], default=None,
                   help="open a single enrollment wizard directly")
    s.set_defaults(func=cmd_gui)

    s = sub.add_parser("lab", help="open the Light Lab dashboard (sunlight/exposure engineering)")
    s.set_defaults(func=cmd_lab)

    s = sub.add_parser("face-status", help="show Facial Scan enrollment status for a user")
    s.add_argument("--user", default=os.environ.get("USER", ""))
    s.set_defaults(func=cmd_face_status)

    s = sub.add_parser("emergency-off", help="immediately disable biometrics; password-only mode (root)")
    s.add_argument("--reason", default="")
    s.set_defaults(func=cmd_emergency_off)

    s = sub.add_parser("emergency-on", help="re-enable biometrics after emergency-off (root)")
    s.set_defaults(func=cmd_emergency_on)

    s = sub.add_parser("fingerprint", help="Print Scan (fprintd) tools")
    fp = s.add_subparsers(dest="fp_cmd", required=True)
    for n in ("status", "verify", "delete"):
        q = fp.add_parser(n)
        q.add_argument("--user", default=os.environ.get("USER", ""))
        q.set_defaults(func=cmd_fingerprint)
    q = fp.add_parser("enroll")
    q.add_argument("--user", default=os.environ.get("USER", ""))
    q.add_argument("--finger", default=None, help="e.g. right-index-finger")
    q.set_defaults(func=cmd_fingerprint)
    return p


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        sys.exit(0)
    args.func(args)


if __name__ == "__main__":
    main()
