# Threat Model

## Assets
- User account/session on the machine.
- Facial embeddings and fingerprint enrollment (biometric templates).
- Integrity of the PAM authentication path.

## Adversaries
- **A1 Opportunistic local attacker**: someone at the unlocked/locked laptop trying a photo, phone playback, mask or look-alike.
- **A2 Malicious local process** running as the user or another unprivileged user.
- **A3 Remote attacker**: SSH/network access.
- **A4 Stolen disk**: offline access to template store.

## Controls in this implementation
- **Password always available**: account password, `/etc/passwd`, `/etc/shadow`, `/etc/pam.d/sudo`, `polkit` stacks are never modified. Biometrics are `sufficient`/noninteractive slot modules only.
- **Face anti-spoofing**: MiniFASNet-V2 passive PAD + burst micro-motion + dark/noise gating; strict threshold/fail-closed behavior. Setup uses a brief visible full-screen colour/dot light stage (about 0.7 s) in the capture wizard and a manual `Capture 3D Light Burst` action in Light Lab. Lock-screen structured flash is **not** enabled on Plasma 6.7.5 (requires lock-screen QML pattern display / Plasma 6.8 integration).
- **Matching**: raw + relit + face-region grey-world colour-normalised views are scored against raw and colour-cast-simulated anchors; best verified frame wins. A dense 468-point MediaPipe Face Mesh ONNX runs live (~2 ms/frame CPU) and canonical shape is checked when an encrypted mesh packet exists; expression-robust trimmed RMS distance guards against look-alikes. The mesh provides relative shape inferred from RGB, not true metric depth.
- **Rate limiting**: 5 judged face failures within 10 min pause Facial Scan for 5 min; no effect on password. KDE biometric slot non-matches return `PAM_AUTH_ERR` (slot stays armed); password-bearing stacks return `PAM_AUTHINFO_UNAVAIL` so `pam_faillock` never counts a face attempt.
- **Remote/lid abuse**: daemon allows authentication for root, the target user's own uid, or known greeter users. It does not check lid/SSH itself — PAM callers only run locally; harden with `pam_access`/polkit rules when exposing further surfaces.
- **Template storage**: `/var/lib/univ-security` is root-only (0700 files 0600); no images stored; embeddings live in root-only JSON and dense 3D mesh packets in per-user AES-256-GCM encrypted `.mesh.enc` files with a random 0600 key under `keys/template.key`; audit log hash-chained. TPM 2.0 sealing of the key is a future hardening step (`/dev/tpmrm0` exists; `tpm2-tools` not installed).
- **Emergency-off**: `sudo univ-security emergency-off` writes `/run/univ-security.disabled` (outside systemd's RuntimeDirectory so it survives daemon stop) + `/run/univ-security/disabled` + `/var/lib/univ-security/EMERGENCY_OFF`; `pam_lumenid.so` returns `PAM_AUTHINFO_UNAVAIL` silently, daemon ignores auth/enroll commands, service stops, PAM override is removed and original lock-screen QML restored. Account passwords/sudo/polkit are never modified.
- **Daemon**: systemd `NoNewPrivileges`, `PrivateNetwork`, `RestrictAddressFamilies=AF_UNIX`, `ProtectSystem=strict`, `ProtectHome=read-only`, `ProtectKernel*`, `RestrictNamespaces`, `MemoryDenyWriteExecute`.
- **Enrollment authorization**: root or the matching uid only; GUI self-enrollment accepted. Fingerprint enrollment is authorized by polkit (`auth_self_keep`).

## Residual risks (accepted, documented honestly)
- **RGB-only webcam** with no IR/depth: high-quality video replay, 3D masks, or a determined look-alike may pass. MiniFASNet is a passive 2D CNN and is not certified PAD.
- **Screen-flash structured photometric liveness** currently runs only in the visible setup wizard and Light Lab; the dark-room setup preview additionally raises panel backlight to max and shows a white ring light around the screen. Active pattern display at the lock screen is not enabled and needs Plasma 6.8 theming/full evaluation; the lock-screen scan only raises the panel backlight to max and restores it. The light stage covers the screen (window/cursor visible), not the whole room.
- **Mesh/geometry coverage**: existing enrollments created before the mesh update have no geometry or mesh packet; re-enroll Facial Scan in Settings to activate the geometry + dense-mesh guard. Mesh + geometry thresholds need validation on real held-out captures across lighting conditions.
- **Fingerprint**: community `libfprint` driver disables the Goodix TLS pairing (zeroed PSK) and is experimental; convenience-tier. Firmware initialization carries a small brick risk.
- **Face unlock is not enabled on `sudo`, polkit admin prompts, or root** by default.
- **KWallet** is not unlocked by a face login (password still needed after login).
- **Template poisoning** is mitigated but not eliminated: adaptive slots require success + high confidence + liveness + time/novelty gates + anchor drift floor, capped at 8.
- **TPM sealing of the template key not yet active** in v0.1; root-only file permissions + AES-GCM packet encryption + audit chain only.

## Out of scope
- Full-disk encryption unlock.
- Multi-user enrollment UI beyond the current account.
- Face ID-equivalent security claims. Iris/retina recognition is impossible with the installed 720p RGB camera (≈20–25 px per iris at 50 cm vs ISO/IEC 19794-6 ≥100 px, preferably 200 px).
