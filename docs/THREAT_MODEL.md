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
- **Face anti-spoofing**: MiniFASNet-V2 passive PAD + burst micro-motion + dark/noise gating; stricter threshold/fail-closed behavior; optional structured-flash photometric cues planned with Plasma 6.8 theme and GUI.
- **Rate limiting**: 5 judged face failures within 10 min pause Facial Scan for 5 min; no effect on password. KDE biometric slot non-matches return `PAM_AUTH_ERR` (slot stays armed); password-bearing stacks return `PAM_AUTHINFO_UNAVAIL` so `pam_faillock` never counts a face attempt.
- **Remote/lid abuse**: daemon allows authentication for root, the target user's own uid, or known greeter users. It does not check lid/SSH itself — PAM callers only run locally; harden with `pam_access`/polkit rules when exposing further surfaces.
- **Template storage**: `/var/lib/univ-security` is root-only (0700 files 0600); no images stored; audit log hash-chained. TPM 2.0 sealing of the embedding store is a planned hardening step (the machine has `/dev/tpmrm0`).
- **Daemon**: systemd `NoNewPrivileges`, `PrivateNetwork`, `RestrictAddressFamilies=AF_UNIX`, `ProtectSystem=strict`, `ProtectHome=read-only`, `ProtectKernel*`, `RestrictNamespaces`, `MemoryDenyWriteExecute`.
- **Enrollment authorization**: root or the matching uid only; GUI self-enrollment accepted. Fingerprint enrollment is authorized by polkit (`auth_self_keep`).

## Residual risks (accepted, documented honestly)
- **RGB-only webcam** with no IR/depth: high-quality video replay, 3D masks, or a determined look-alike may pass. MiniFASNet is a passive 2D CNN and is not certified PAD.
- **Screen-flash structured photometric liveness** is designed (`themes/`, capture hooks) but active pattern display at the lock screen requires Plasma 6.8 theming and full evaluation.
- **Fingerprint**: community `libfprint` driver disables the Goodix TLS pairing (zeroed PSK) and is experimental; convenience-tier. Firmware initialization carries a small brick risk.
- **Face unlock is not enabled on `sudo`, polkit admin prompts, or root** by default.
- **KWallet** is not unlocked by a face login (password still needed after login).
- **Template poisoning** is mitigated but not eliminated: adaptive slots require success + high confidence + liveness + time/novelty gates + anchor drift floor, capped at 8.
- **TPM sealing not yet active** in v0.1; root-only file permissions + audit chain only.

## Out of scope
- Full-disk encryption unlock.
- Multi-user enrollment UI beyond the current account.
- Face ID-equivalent security claims. Iris/retina recognition is impossible with the installed 720p RGB camera (≈20–25 px per iris at 50 cm vs ISO/IEC 19794-6 ≥100 px, preferably 200 px).
