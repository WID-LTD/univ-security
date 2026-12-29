# Install, Rollback & Uninstall

## What the Linux integration touches
| Path | Purpose |
|---|---|
| `/usr/lib/security/pam_lumenid.so` | Facial Scan PAM client |
| `/etc/pam.d/kde-smartcard` | Facial Scan biometric slot (backup stored in `~/univ-security-backups/`) |
| `/usr/share/plasma/shells/org.kde.plasma.desktop/contents/lockscreen/MainBlock.qml` | Optional label patch: `(or use Facial Scan)` (backup in `~/univ-security-backups/`) |
| `/etc/systemd/system/univ-security.service` | Root daemon |
| `/var/lib/univ-security/` | Root-only embeddings, encrypted 3D mesh packet, template key + audit log (0600/0700) |
| `/run/univ-security/daemon.sock` | Local socket |
| `/run/univ-security.disabled` | Emergency-off marker outside systemd RuntimeDirectory (PAM skips biometrics silently when present) |
| `/usr/lib/qt6/plugins/plasma/kcms/systemsettings/kcm_univsecurity.so` | Native System Settings KCM (no app-menu entry) |
| `~/.config/kscreenlockerrc` | `[Authenticators] Fingerprint=true` |
| `~/.config/univ-security/fingerprints.json` | Fingerprint nicknames (0600; no biometric data) |
| `/usr/local/bin/univ-security` | Launcher symlink |
| `fprintd`, `libfprint-goodix-538d-git` (AUR) | Print Scan |

Boot login (`/etc/pam.d/plasmalogin`) deliberately keeps the vendor **password-only** stack;
no biometric modules are installed there. Password files, `sudo`, `polkit` stacks are **never modified**.

## Emergency-off (instant, no password changes)
```bash
sudo univ-security emergency-off --reason "need password-only"
```
This writes `/run/univ-security.disabled`, `/run/univ-security/disabled` and `/var/lib/univ-security/EMERGENCY_OFF`
(checked by `pam_lumenid.so` and the daemon), disables/stops the daemon, removes our
`/etc/pam.d/kde-smartcard` override and restores the original KDE lock-screen QML.
The account password, `/etc/passwd`, `/etc/shadow`, `sudo` and `polkit` are untouched;
the lock-screen password field and boot login work immediately. Re-enable later with
`sudo univ-security emergency-on`. From a TTY: `Ctrl+Alt+F3` → log in with password.

## Rollback (always safe)
```bash
sudo scripts/rollback.sh       # sets kill-switch markers, disables daemon, removes PAM overrides, restores QML
```

## Uninstall
```bash
sudo univ-security emergency-off   # or keep kill-switch markers and remove files manually
sudo systemctl disable --now univ-security
sudo rm -f /usr/lib/security/pam_lumenid.so /etc/pam.d/kde-smartcard \
           /etc/systemd/system/univ-security.service \
           /usr/lib/qt6/plugins/plasma/kcms/systemsettings/kcm_univsecurity.so \
           /usr/local/bin/univ-security
# optional lock-screen label patch: restore from backup if desired
# sudo cp -a ~/univ-security-backups/login-fix-*/MainBlock.qml.orig \
#   /usr/share/plasma/shells/org.kde.plasma.desktop/contents/lockscreen/MainBlock.qml
sudo rm -rf /var/lib/univ-security
sudo pacman -Rns libfprint-goodix-538d-git fprintd   # follow prompts; restores repo libfprint if needed
# restore vendor PAM: remove overrides above so /usr/lib/pam.d/* applies again
```
