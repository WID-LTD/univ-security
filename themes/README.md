# UNIV SECURITY — Lock/Login Animation Themes (Design Assets)

These QML components are the animation designs for the next Plasma 6.8+ layer:

| File | Purpose |
|---|---|
| `face_mesh/FaceMeshScan.qml` | Stylised **3D face point-cloud mesh** with a sweeping scan plane. States: `idle`, `scanning`, `success`, `error`. |
| `fingerprint_scan/FingerprintScan.qml` | Animated **fingerprint ridge** with moving scan line. Same state contract. |

Both are self-contained `QtQuick 2.15` `Canvas` items (no QtQuick 3D dependency), so they run
inside KDE lock-screen / login QML themes, a Kenning-compatible animation theme, or a Qt6
QML overlay in the UNIV SECURITY app.

## State contract (driven by the `univ-security` daemon / PAM)

| State | When | Visual |
|---|---|---|
| `idle` | Lock screen waiting, no scan running | Slow-rotating blue mesh / amber ridges, "STANDBY" |
| `scanning` | `pam_lumenid.so` has started a Facial Scan attempt (or `pam_fprintd` for Print Scan) | Bright cyan sweeping scan plane / amber-white scan line |
| `success` | PAM authentication succeeded | Green flash, "IDENTITY VERIFIED" / "FINGERPRINT MATCHED" |
| `error` | PAM returned non-match/timeout | Red pulse, "SCAN FAILED" |

Suggested bridge once Plasma 6.8.4 is installed (requires the deferred system upgrade):

1. Install `themes/face_mesh/FaceMeshScan.qml` as the lock-screen Face animation theme and
   `themes/fingerprint_scan/FingerprintScan.qml` as the Fingerprint theme.
2. Wire state from the existing PAM error/info messages (`Facial Scan`, `Face not recognized`,
   etc.) or from `univ-security` daemon status over DBus/socket.
3. In Plasma 6.8+, enable the native selectable methods in `~/.config/kscreenlockerrc`:
   ```ini
   [Authenticators]
   Face=true
   Fingerprint=true
   ```
   and provide `/etc/pam.d/kde-face` with `pam_lumenid.so` (same managed block as
   `packaging/pam/kde-smartcard`, placed after `pam_nologin`/`pam_faillock preauth`).

Until the upgrade, the current Plasma 6.7.5 setup runs Facial Scan automatically in the
noninteractive `kde-smartcard` slot and the desktop app (`univ-security gui`) shows the same
animated mesh and fingerprint widgets.
