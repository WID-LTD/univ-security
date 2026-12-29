"""Emergency off/on for UNIV SECURITY biometrics.

Emergency-off is deliberately blunt and does NOT touch account passwords,
sudo/polkit, KDE's password stack or the user's data:
  1. writes an emergency marker checked by the PAM module and daemon;
  2. disables/stops the biometric daemon;
  3. removes our /etc/pam.d/kde-smartcard override so vendor PAM is used;
  4. restores the original KDE lock-screen MainBlock.qml if a backup exists
     (or reverses our label substitution).

The lock-screen password field and boot login remain untouched throughout.
"""
from __future__ import annotations

import glob
import os
import shutil
import subprocess
from pathlib import Path

from .config import DATA_DIR, EMERGENCY_RUN_MARKER, RUN_DIR

LOCK_QML = Path("/usr/share/plasma/shells/org.kde.plasma.desktop/contents/lockscreen/MainBlock.qml")
PAM_OVERRIDE = Path("/etc/pam.d/kde-smartcard")
REPO_ROOT = Path(__file__).resolve().parent.parent
PAM_SOURCE = REPO_ROOT / "packaging" / "pam" / "kde-smartcard"
MARKER_RUN = EMERGENCY_RUN_MARKER
MARKER_RUN_LEGACY = RUN_DIR / "disabled"
MARKER_DATA = DATA_DIR / "EMERGENCY_OFF"


def _require_root() -> None:
    if os.geteuid() != 0:
        raise PermissionError("run with sudo: sudo univ-security emergency-off")


def _systemctl(*args: str) -> None:
    if shutil.which("systemctl"):
        subprocess.run(["systemctl", *args], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, check=False)


def _touch_marker(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    try:
        os.chmod(path, 0o644)
    except OSError:
        pass


def _remove_markers() -> None:
    for p in (MARKER_RUN, MARKER_RUN_LEGACY, MARKER_DATA):
        try:
            p.unlink()
        except FileNotFoundError:
            pass
        except OSError:
            pass


def _restore_lockscreen_qml() -> str:
    """Restore the vendor MainBlock.qml from the newest UNIV backup if possible."""
    if not LOCK_QML.exists():
        return "lock-screen QML not found (skipped)"
    candidates = []
    for pattern in ("/home/*/univ-security-backups/*/MainBlock.qml.orig",
                    "/home/*/univ-security-backups/*/lockscreen/MainBlock.qml.orig",
                    "/root/univ-security-backups/*/MainBlock.qml.orig"):
        for p in glob.glob(pattern):
            try:
                candidates.append((Path(p).stat().st_mtime, Path(p)))
            except OSError:
                pass
    if candidates:
        candidates.sort(key=lambda item: item[0], reverse=True)
        src = candidates[0][1]
        try:
            shutil.copy2(src, LOCK_QML)
            return f"lock-screen QML restored from {src}"
        except Exception as exc:
            return f"could not restore lock-screen QML backup: {exc}"
    try:
        txt = LOCK_QML.read_text(errors="ignore")
        new = txt.replace("(or use Facial Scan)", "(or scan your smartcard)")
        if new != txt:
            LOCK_QML.write_text(new)
            return "lock-screen label reverted (no backup file found)"
        return "lock-screen QML already original"
    except Exception as exc:
        return f"could not revert lock-screen label: {exc}"


def _patch_lockscreen_qml() -> str:
    try:
        txt = LOCK_QML.read_text(errors="ignore")
        if "(or use Facial Scan)" in txt:
            return "lock-screen QML already patched"
        if "(or scan your smartcard)" not in txt:
            return "lock-screen label pattern not found (skipped)"
        backup_dir = None
        target = os.environ.get("SUDO_USER", "")
        if target:
            try:
                from pwd import getpwnam
                pw = getpwnam(target)
                backup_dir = Path(pw.pw_dir) / "univ-security-backups" / "lockscreen"
            except Exception:
                backup_dir = None
        if backup_dir is not None:
            orig = backup_dir / "MainBlock.qml.orig"
            if not orig.exists():
                try:
                    backup_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(LOCK_QML, orig)
                    try:
                        from pwd import getpwnam
                        pw = getpwnam(target)
                        os.chown(backup_dir, pw.pw_uid, pw.pw_gid)
                        os.chown(orig, pw.pw_uid, pw.pw_gid)
                    except Exception:
                        pass
                except Exception:
                    pass
        LOCK_QML.write_text(txt.replace("(or scan your smartcard)", "(or use Facial Scan)"))
        return "lock-screen label patched"
    except Exception as exc:
        return f"could not patch lock-screen label: {exc}"


def emergency_off(reason: str = "") -> dict:
    """Immediately disable biometrics and restore password-only lock screen."""
    _require_root()
    _touch_marker(MARKER_RUN, (reason or "emergency off").strip() + "\n")
    _touch_marker(MARKER_RUN_LEGACY, (reason or "emergency off").strip() + "\n")
    _touch_marker(MARKER_DATA, (reason or "emergency off").strip() + "\n")
    _systemctl("disable", "--now", "univ-security.service")
    pam_note = "PAM override not present"
    if PAM_OVERRIDE.exists():
        try:
            txt = PAM_OVERRIDE.read_text(errors="ignore")
            if "UNIV SECURITY" in txt:
                PAM_OVERRIDE.unlink()
                pam_note = "removed our PAM lock-screen override (vendor /usr/lib/pam.d/kde-smartcard active)"
            else:
                pam_note = "PAM override did not contain UNIV SECURITY marker (left untouched)"
        except Exception as exc:
            pam_note = f"could not remove PAM override: {exc}"
    qml_note = _restore_lockscreen_qml()
    return {"ok": True, "status": "emergency_off", "pam": pam_note, "lockscreen": qml_note,
            "daemon": "disabled and stopped", "password": "untouched and always works",
            "markers": [str(MARKER_RUN), str(MARKER_RUN_LEGACY), str(MARKER_DATA)]}


def emergency_on() -> dict:
    """Re-enable biometrics after an emergency-off."""
    _require_root()
    _remove_markers()
    notes = []
    if PAM_SOURCE.exists() and not PAM_OVERRIDE.exists():
        try:
            shutil.copy2(PAM_SOURCE, PAM_OVERRIDE)
            os.chmod(PAM_OVERRIDE, 0o644)
            notes.append("installed PAM lock-screen override")
        except Exception as exc:
            notes.append(f"PAM install failed: {exc}")
    notes.append(_patch_lockscreen_qml())
    _systemctl("daemon-reload")
    _systemctl("enable", "--now", "univ-security.service")
    return {"ok": True, "status": "emergency_on", "notes": notes,
            "daemon": "enabled and started"}
