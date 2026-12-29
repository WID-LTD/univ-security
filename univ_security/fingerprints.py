"""Fingerprint metadata, per-finger helpers and login-log reader.

fprintd stores one print per finger name but has no nickname or per-finger UI
metadata.  Nicknames live in the user's config directory; the helpers here
keep that file tiny, private (0600) and atomic.  Everything in this module is
GUI-independent and easy to unit-test.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

# Display names used across the Print Scan manager.
FINGER_LABELS: dict[str, str] = {
    "right-thumb": "Right thumb",
    "right-index-finger": "Right index finger",
    "right-middle-finger": "Right middle finger",
    "right-ring-finger": "Right ring finger",
    "right-little-finger": "Right little finger",
    "left-thumb": "Left thumb",
    "left-index-finger": "Left index finger",
    "left-middle-finger": "Left middle finger",
    "left-ring-finger": "Left ring finger",
    "left-little-finger": "Left little finger",
}

FINGER_ORDER: tuple[str, ...] = (
    "right-thumb", "right-index-finger", "right-middle-finger",
    "right-ring-finger", "right-little-finger",
    "left-thumb", "left-index-finger", "left-middle-finger",
    "left-ring-finger", "left-little-finger",
)

# Positions on the two-hand widget, left to right on screen.  Palms face the
# viewer: thumbs point toward the centre (left hand thumb on its right side,
# right hand thumb on its left side).
HAND_LAYOUT: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("left", "Left hand", (
        "left-little-finger", "left-ring-finger", "left-middle-finger",
        "left-index-finger", "left-thumb",
    )),
    ("right", "Right hand", (
        "right-thumb", "right-index-finger", "right-middle-finger",
        "right-ring-finger", "right-little-finger",
    )),
)

FINGER_LENGTHS: dict[str, float] = {
    "left-little-finger": 0.62, "right-little-finger": 0.62,
    "left-ring-finger": 0.80, "right-ring-finger": 0.80,
    "left-middle-finger": 0.94, "right-middle-finger": 0.94,
    "left-index-finger": 0.88, "right-index-finger": 0.88,
    "left-thumb": 0.66, "right-thumb": 0.66,
}


def finger_label(name: str) -> str:
    return FINGER_LABELS.get(name, name.replace("-", " ").title())


# ---------------------------------------------------------------------------
# fprintd helpers
# ---------------------------------------------------------------------------

def parse_enrolled_fingers(output: str) -> list[str]:
    """Parse ``fprintd-list`` output into canonical finger names."""
    found: list[str] = []
    for line in (output or "").splitlines():
        m = re.search(r"#\d+:\s*([a-z][a-z-]+finger|[a-z]+-thumb)\s*$", line.strip())
        if not m:
            continue
        name = m.group(1)
        if name in FINGER_LABELS and name not in found:
            found.append(name)
    order = {name: i for i, name in enumerate(FINGER_ORDER)}
    found.sort(key=lambda n: order.get(n, 99))
    return found


def _default_runner(cmd: list[str], timeout: int = 10):
    try:
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, timeout=timeout)
        return r.returncode, r.stdout
    except FileNotFoundError:
        return 127, f"{cmd[0]} not found"
    except subprocess.TimeoutExpired:
        return 124, f"{cmd[0]} timed out"


def enrolled_fingers(user: str, runner=None) -> list[str]:
    """Return enrolled fingers for *user* in stable left/right hand order."""
    run = runner or _default_runner
    try:
        rc, out = run(["fprintd-list", user], 15)
    except Exception as exc:
        return []
    if rc != 0 and "Fingerprints for user" not in out:
        return []
    return parse_enrolled_fingers(out)


def delete_all_fingers(user: str, runner=None) -> tuple[bool, str]:
    run = runner or _default_runner
    rc, out = run(["fprintd-delete", user], 60)
    return rc == 0, out


# ---------------------------------------------------------------------------
# Nicknames (persisted app-side because fprintd has no metadata field)
# ---------------------------------------------------------------------------

def nickname_path() -> Path:
    override = os.environ.get("UNIV_FINGERPRINT_NICKNAMES")
    if override:
        return Path(override)
    return Path.home() / ".config" / "univ-security" / "fingerprints.json"


def _clean_nickname(text: str) -> str:
    text = re.sub(r"[\x00-\x1f\x7f]+", " ", str(text or ""))
    return " ".join(text.split())[:48]


def load_nicknames(path: Path | None = None) -> dict[str, str]:
    target = path or nickname_path()
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except Exception:
        return {}
    raw = data.get("nicknames", data) if isinstance(data, dict) else {}
    out: dict[str, str] = {}
    if isinstance(raw, dict):
        for finger, nick in raw.items():
            if finger in FINGER_LABELS:
                clean = _clean_nickname(str(nick))
                if clean:
                    out[finger] = clean
    return out


def _save_nicknames(data: dict[str, str], path: Path | None = None) -> None:
    target = path or nickname_path()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"version": 1, "nicknames": data}, indent=2,
                             ensure_ascii=False) + "\n"
        fd, tmp = tempfile.mkstemp(prefix=".fingerprints-", dir=str(target.parent))
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
            os.replace(tmp, target)
        finally:
            try:
                if os.path.exists(tmp):
                    os.unlink(tmp)
            except Exception:
                pass
    except Exception:
        pass


def set_nickname(finger: str, nickname: str, path: Path | None = None) -> dict[str, str]:
    if finger not in FINGER_LABELS:
        return load_nicknames(path)
    data = load_nicknames(path)
    clean = _clean_nickname(nickname)
    if clean:
        data[finger] = clean
    else:
        data.pop(finger, None)
    _save_nicknames(data, path)
    return data


def remove_nickname(finger: str, path: Path | None = None) -> dict[str, str]:
    data = load_nicknames(path)
    data.pop(finger, None)
    _save_nicknames(data, path)
    return data


# ---------------------------------------------------------------------------
# Fingerprint login log panel
# ---------------------------------------------------------------------------

_NOISE_PATTERNS = (
    "has not been opened",
    "invalid ack command",
    "invalid protocol command",
    "mcu has no config",
)

_LOG_INTEREST = (
    "fprintd", "pam_fprintd", "fingerprint", "kscreenlocker_greet",
)


def _journal_runner(cmd: list[str], timeout: int = 8):
    try:
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                           text=True, timeout=timeout)
        return r.returncode, r.stdout
    except Exception:
        return 1, ""


def _compact_log_lines(lines: list[str], limit: int) -> list[str]:
    """Compress repetitive reader-warning spam while keeping every login line."""
    out: list[tuple[str, dict]] = []
    for line in lines:
        low = line.lower()
        if not any(word in low for word in _LOG_INTEREST):
            continue
        # Only lock-screen lines that talk about auth/fingerprint/lock attempts,
        # not unrelated compositor chatter.
        if "kscreenlocker_greet" in low and not any(
                w in low for w in ("fingerprint", "fprint", "auth", "lock", "pam_lumenid")):
            continue
        clean = line.rstrip()
        noise = any(p in low for p in _NOISE_PATTERNS)
        if noise:
            # Keep just the text after "]: " so identical warnings aggregate.
            msg = clean.split("]: ", 1)[-1] if "]: " in clean else clean
            if out and out[-1][1].get("noise") and out[-1][0] == msg:
                out[-1][1]["count"] += 1
                continue
            out.append((msg, {"line": clean, "noise": True, "count": 1}))
        else:
            out.append((clean, {"line": clean, "noise": False, "count": 1}))
    result: list[str] = []
    for _key, meta in out:
        line = meta["line"]
        if meta["noise"]:
            count = meta["count"]
            if count > 1:
                # Drop the trailing duplicate counts from original line? No,
                # annotate directly, e.g. "... Invalid ACK (x21)".
                line = f"{line}   [x{count}]"
            else:
                line = f"{line}   [reader warning]"
        result.append(line)
    return result[-limit:] if limit and len(result) > limit else result


def fingerprint_logs(limit: int = 400, runner=None) -> list[str]:
    """Return fingerprint / lock-screen auth log lines for the current boot.

    The full login journal is read, noisy low-level Goodix reader warnings are
    compressed instead of flooding the panel, and the newest *limit* entries
    are returned chronologically.  No password or biometric material is read.
    """
    run = runner or _journal_runner
    cmds = [
        ["journalctl", "-b", "--no-pager", "-o", "short-iso", "-n", "8000"],
        ["journalctl", "--user", "-b", "--no-pager", "-o", "short-iso", "-n", "4000"],
    ]
    lines: list[str] = []
    for cmd in cmds:
        rc, out = run(cmd)
        if rc == 0 and out.strip():
            lines = out.splitlines()
            break
    if not lines:
        return ["No fingerprint login log entries found for this boot."]
    compact = _compact_log_lines(lines, max(1, limit))
    if not compact:
        return ["No fingerprint login events found in this boot yet."]
    return compact
