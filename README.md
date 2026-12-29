# UNIV SECURITY

**Universal, display-illuminated, occlusion- and age-adaptive biometric authentication for Linux, Windows, and macOS.**

UNIV SECURITY adds two on-device biometric sign-in options to your computer:

- **Facial Scan** — RGB-camera face authentication with a live 468-point 3D mesh (ONNX Face Mesh, ~2 ms/frame CPU), raw + shadow-lifted/relit + face-region colour-normalised matching variants, colour-cast/dark/glare/glasses/mask/aging enrollment anchors, passive + micro-motion liveness, and drift-bounded adaptive memory. In a dark room the setup preview raises the panel to maximum brightness and shows a bright white ring light around the screen; normal rooms use a brief visible screen colour/dot light burst (~0.7 s), also available in Light Lab.
- **Print Scan** — fingerprint authentication via `fprintd` with a 10-finger hand manager: green plus icons for empty fingers, amber redo icons for enrolled fingers, enrolled-finger list with rename/nickname and trash/delete controls, 16-capture enrollment guidance, reader restart, and a fingerprint login log panel (works with the built-in Goodix `27c6:538d` reader on Linux using the community libfprint driver).

Everything runs locally. No network, no cloud, no photos stored — only numeric embeddings in a root-only store and an AES-256-GCM encrypted per-user dense 3D mesh/texture packet, with a hash-chained audit log. **Your password always works** and is never modified or disabled.

**Emergency kill switch:** `sudo univ-security emergency-off --reason "..."` immediately disables biometrics, stops the daemon, removes the lock-screen PAM override and restores original lock-screen QML — without touching passwords, `sudo` or `polkit`. Re-enable with `sudo univ-security emergency-on`.

> **Security reality check:** this laptop has a 720p RGB webcam with no IR emitter and no depth sensor.
> UNIV SECURITY is a *convenience* unlock, not Apple Face ID-grade security. Iris/retina scanning is not
> possible with this hardware (≈20 px across the iris at 50 cm vs ≥100 px required by ISO/IEC 19794-6);
> the daemon rejects pure-noise frames instead of guessing. See [docs/THREAT_MODEL.md](docs/THREAT_MODEL.md).

## Current status (reference machine)

| Component | Status |
|---|---|
| Print Scan driver (Goodix `27c6:538d`) | ✅ libfprint community fork built & installed; sensor firmware/PSK initialized; reader detected |
| Facial Scan engine | ✅ YuNet + ArcFace (w600k_mbf) + MiniFASNet-V2 + live 468-point 3D Face Mesh ONNX; 512-d embeddings; raw/relit/colour-normalised views; dark/glare/cast/glasses/mask anchors |
| 3D mesh + encrypted packet | ✅ live mesh during setup/unlock; geometry + dense-mesh shape guard; AES-256-GCM encrypted per-user `.mesh.enc` packet (root-only key) |
| Colour/light normalisation | ✅ face-region grey-world colour-cast correction + virtual fill/backlit rescue; multi-view best-score matching |
| Active illumination | ✅ lazy backlight discovery + systemd-logind fallback for GUI; backlight save → max only during dark scan/capture → restore in `finally` |
| Multi-exposure capture | ✅ probe → normal / glare bracket / dark mode: backlight max + auto re-meter + high-exposure brackets; scan-long boost lease with restore |
| Drift-bounded memory | ✅ immutable anchors + capped adaptive slots (time, novelty, confidence, anchor-drift gates) |
| Daemon / PAM | ✅ `univ-security.service`, `pam_lumenid.so`, KDE lock-screen `kde-smartcard` face slot; boot `plasmalogin` stays vendor password-only |
| Management app | ✅ PySide6/PyQt6 "UNIV SECURITY — Biometric Login" with live camera preview, face-mesh scan overlay, animated fingerprint + progress |
| System Settings entry | ✅ native KCM page inside System Settings (no standalone app-menu entry) |
| Emergency disable | ✅ `sudo univ-security emergency-off` / `emergency-on`; PAM silent skip + daemon stop + QML restore |
| Plasma 6.8 animation themes | 🎨 QML design assets in `themes/` (3D point-cloud face mesh + animated fingerprint); integration after Plasma 6.8 upgrade |
| Windows / macOS / FreeBSD adapters | 🧭 architecture + packaging hooks and docs; build-verified via CI, hardware integration on those OSes still to be completed |
| Research evaluation | 🧪 protocol in `docs/PROTOCOL.md`; AgeDB/RMFRD + live attack suite planned |

The reference machine currently runs **Plasma 6.7.5** because the official repo upgrade was ~2.65 GiB at ~100 KB/s.
On 6.7.5, Facial Scan runs automatically in the pre-6.8 noninteractive biometric slot (`kde-smartcard`) while
Print Scan uses `kde-fingerprint`; both fall through to password. The upgrade to 6.8.4 enables the native
selectable **Face / Fingerprint / Password** row and the QML animation themes; PAM blocks are migration-ready.

## How it works

```
KDE lock screen (Plasma 6.7.5)              Boot login (plasmalogin)
  kde (password)  kde-fingerprint (Print)     /usr/lib/pam.d/plasmalogin
  kde-smartcard (Facial Scan, automatic)      vendor password-only stack
        │                                     (no biometrics before pam_unix)
        └────────────── PAM ────────────────────────────┘
                         │
              pam_lumenid.so / pam_fprintd.so
                         │ Unix socket (/run/univ-security/daemon.sock)
                         ▼
        lumenidd (root systemd service, hardened)
        ├─ V4L2 camera by VID:PID (0c45:671b, never virtual loopback)
        ├─ probe → normal | glare bracket (min exposure, gain 1) | dark (backlight max only during capture)
        ├─ YuNet face detection → alignment → ArcFace 512-d embedding
        ├─ raw + relit + grey-world colour-normalised views (best verified frame wins)
        ├─ live 468-point 3D mesh ONNX → canonical shape guard
        ├─ MiniFASNet-V2 liveness + burst micro-motion
        ├─ anchor + drift-bounded adaptive gallery (condition-tagged)
        └─ root-only store + AES-256-GCM encrypted mesh packet + hash-chained audit log
                         ▲
        UNIV SECURITY management app (Facial Scan / Print Scan wizards + live preview)
```

## Repository layout

```
univ_security/        Python core (portable vision, gallery, capture, daemon, CLI, GUI)
tools/                PAM module (C), PAM dry-run harness
packaging/            PAM stacks, systemd unit, desktop entries
themes/               Plasma 6.8 QML animation design assets (face mesh, fingerprint)
models/               Model download script + hashes (weights not committed)
tests/                Unit tests (mock/synthetic, no hardware required)
docs/                 Install, threat model, protocol, uninstall, results
.github/workflows/    CI matrix: Linux, Windows, macOS
```

## Quick start (reference Linux machine)

```bash
# service
sudo systemctl status univ-security
univ-security doctor

# Facial Scan (CLI; the GUI opens a visual wizard with live 3D mesh)
sudo univ-security enroll --user "$USER"
univ-security verify --user "$USER"
univ-security face-status --user "$USER"

# Emergency: instant password-only mode (never touches your password)
sudo univ-security emergency-off --reason "need password only"
# Re-enable biometrics later
sudo univ-security emergency-on

# Print Scan
univ-security fingerprint status
univ-security fingerprint enroll --user "$USER"   # touch the sensor when prompted

# Management app
univ-security gui
```

Or open **System Settings → System → UNIV SECURITY** — a native KCM page inside the System Settings
window (Facial Scan setup/remove, Print Scan fingerprint manager for all 10 fingers, login password link).
The standalone app-menu entry is intentionally not installed; the only pop-up is the live capture wizard
launched from the Settings page. During setup the wizard overlays a brief (~0.7 s) full-screen colour/dot
light stage while capturing and drawing the live 468-point mesh. If the preview detects a dark room it raises
the display backlight to maximum and switches to a white ring light around the screen so the face and mesh
stay visible. Light Lab adds **Capture 3D Light Burst** for testing in dim/coloured light.

Print Scan opens the **10-finger hand manager**: empty fingers show a green plus, enrolled fingers show an
amber redo arrow; the enrolled list at the top supports nicknames and per-finger delete, and the bottom panel
shows fingerprint/lock-screen login logs from the current boot. Redoing a finger deletes its old samples and
runs the full 16-capture Goodix enrollment again; enrolling a second finger enables the driver's cross-finger
fixed-pattern calibration and improves genuine-match accuracy.

> **Existing enrollment:** if Facial Scan was enrolled before the 3D-mesh/geometry update, re-enroll it in
> Settings (or `sudo univ-security enroll`) so the geometry and encrypted mesh guards become active. Until
> then raw/relit/colour-normalised matching still works and `face-status` reports `geometry_guards: false` /
> `mesh.present: false`.

## Linux / KDE integration

- **Lock screen (Plasma 6.7.5):**
  - `kde-fingerprint` — stock `pam_fprintd.so` (Print Scan).
  - `kde-smartcard` — overridden at `/etc/pam.d/kde-smartcard` to run `pam_lumenid.so` (Facial Scan) with
    `pam_nologin`/`pam_faillock preauth` gates. Password stack `/etc/pam.d/kde` is untouched.
- **Boot login (`plasmalogin`):** vendor password-only stack (`/usr/lib/pam.d/plasmalogin`). Do **not**
  put `pam_lumenid.so`/`pam_fprintd.so` before `pam_unix.so` here: PAM runs modules sequentially, so the
  password prompt is blocked while face/fingerprint wait and time out, making typed passwords disappear and
  login look like it fails by itself. Lock-screen biometrics start again after login. Parallel selectable
  Face/Fingerprint login arrives with Plasma 6.8 native biometric support.
- **Lock-screen status:** `pam_lumenid.so` sends a single `pam_info("Facial Scan is scanning…")` status (not
  `pam_error`) so the lock screen shows it above the password field without the reject animation; the bundled
  installer also relabels the lock-screen smartcard hint to `(or use Facial Scan)`.
- **Plasma 6.8+:** set `[Authenticators] Face=true Fingerprint=true` in `~/.config/kscreenlockerrc`; create
  `/etc/pam.d/kde-face` with the same managed block as `packaging/pam/kde-smartcard`.
- **Emergency-off / rollback:** `sudo univ-security emergency-off` writes instant kill-switch markers
  (`/run/univ-security.disabled`, `/run/univ-security/disabled`, `/var/lib/univ-security/EMERGENCY_OFF`) checked by `pam_lumenid.so` and the
  daemon, stops/disables the service, removes our PAM override and restores original lock-screen QML.
  `sudo scripts/rollback.sh` does the same plus restores backups; account passwords/sudo/polkit are untouched.

## Cross-platform plan

| Surface | Linux | Windows 10/11 | macOS 12+ | FreeBSD/PAM Unix |
|---|---|---|---|---|
| Core / ONNX engine | ✅ | CI build | CI build | CI build |
| Camera + manual exposure | V4L2 | Media Foundation (adapter) | AVFoundation (adapter) | V4L2/uvideo |
| Lock/login hook | PAM / KDE | Credential Provider DLL (planned) | PAM + Authorization adapter (planned) | PAM |
| Fingerprint | fprintd + Goodix 538d | Windows Hello / WBF native | Touch ID native | fprintd where available |
| Active illumination | sysfs backlight ✅ | WMI brightness (planned) | IOKit brightness (planned) | backlight where exposed |
| Template sealing | TPM 2.0 (planned) | DPAPI-NG/TPM | Keychain/Secure Enclave | OS keystore/fallback |

## Model provenance and licenses

Weights are **not committed** (download script in `models/README.md`; SHA-256 recorded). Pretrained face
models are subject to their upstream licenses; InsightFace weights are research/non-commercial. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## License

MIT (original code). See [LICENSE](LICENSE).
