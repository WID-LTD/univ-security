"""At-rest encryption for UNIV SECURITY biometric packets.

Templates stay root-only on disk; the dense 3D mesh packet is additionally
encrypted with AES-256-GCM using a random per-machine key (0600, root only).
No raw photos are stored. Graceful fallback: if ``cryptography`` is missing or
a packet is unreadable, callers fail closed for mesh checking while ordinary
embedding recognition can still report that the packet is unavailable.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
from pathlib import Path

try:  # pragma: no cover - dependency presence is environment-specific
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
except Exception:  # pragma: no cover
    AESGCM = None

PACKET_VERSION = 1


class PacketCryptoError(Exception):
    pass


class TemplateCipher:
    """AES-256-GCM helper backed by a random machine key in the data dir."""

    def __init__(self, key_path: Path):
        self.key_path = Path(key_path)

    def _key(self) -> bytes:
        if AESGCM is None:
            raise PacketCryptoError("cryptography package is not installed")
        self.key_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.key_path.parent, 0o700)
        except OSError:
            pass
        if not self.key_path.exists():
            key = secrets.token_bytes(32)
            try:
                fd = os.open(self.key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(fd, "wb") as f:
                    f.write(key)
            except FileExistsError:
                pass
            except Exception as exc:
                raise PacketCryptoError(f"cannot create template key: {exc}") from exc
        try:
            key = self.key_path.read_bytes()
        except Exception as exc:
            raise PacketCryptoError(f"cannot read template key: {exc}") from exc
        if len(key) != 32:
            raise PacketCryptoError("template key has invalid length")
        return key

    def encrypt(self, obj: dict, aad: bytes = b"") -> dict:
        if AESGCM is None:
            raise PacketCryptoError("cryptography package is not installed")
        key = self._key()
        nonce = secrets.token_bytes(12)
        plain = json.dumps(obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
        ct = AESGCM(key).encrypt(nonce, plain, aad or None)
        return {
            "version": PACKET_VERSION,
            "alg": "AES-256-GCM",
            "nonce": base64.b64encode(nonce).decode("ascii"),
            "ciphertext": base64.b64encode(ct).decode("ascii"),
        }

    def decrypt(self, packet: dict, aad: bytes = b"") -> dict:
        if AESGCM is None:
            raise PacketCryptoError("cryptography package is not installed")
        if not isinstance(packet, dict) or packet.get("version") != PACKET_VERSION:
            raise PacketCryptoError("unsupported or malformed encrypted packet")
        try:
            nonce = base64.b64decode(packet["nonce"], validate=True)
            ct = base64.b64decode(packet["ciphertext"], validate=True)
            plain = AESGCM(self._key()).decrypt(nonce, ct, aad or None)
            obj = json.loads(plain.decode("utf-8"))
        except PacketCryptoError:
            raise
        except Exception as exc:
            raise PacketCryptoError("packet decryption failed") from exc
        if not isinstance(obj, dict):
            raise PacketCryptoError("packet payload is not an object")
        return obj


def packet_sha256(packet: dict) -> str:
    body = json.dumps(packet, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(body).hexdigest()
