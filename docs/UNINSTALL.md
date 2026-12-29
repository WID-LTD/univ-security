# Install, Rollback & Uninstall

## What the Linux integration touches
| Path | Purpose |
|---|---|
| `/usr/lib/security/pam_lumenid.so` | Facial Scan PAM client |
| `/etc/pam.d/kde-smartcard` | Facial Scan biometric slot (backup stored in `~/univ-security-backups/`) |
| `/etc/pam.d/plasmalogin` | Login stack: `pam_lumenid.so` + `pam_fprintd.so` sufficient before password |
| `/etc/systemd/system/univ-security.service` | Root daemon |
| `/var/lib/univ-security/` | Root-only embeddings + audit log (0600/0700) |
| `/run/univ-security/daemon.sock` | Local socket |
| `/usr/share/applications/univ-security.desktop` | App menu entry |
| `/usr/share/plasma/systemsettings/externalmodules/univ-security.desktop` | System Settings entry |
| `~/.config/kscreenlockerrc` | `[Authenticators] Fingerprint=true` |
| `/usr/local/bin/univ-security` | Launcher symlink |
| `fprintd`, `libfprint-goodix-538d-git` (AUR) | Print Scan |

Password files, `sudo`, `polkit` stacks are **never modified**.

## Rollback (always safe)
```bash
scripts/rollback.sh            # restores PAM backups, disables daemon, removes PAM overrides
```
Emergency: `Ctrl+Alt+F3` → log in with password → run rollback or copy files back from
`~/univ-security-backups/phase0-*/`.

## Uninstall
```bash
sudo systemctl disable --now univ-security
sudo rm -f /usr/lib/security/pam_lumenid.so /etc/pam.d/kde-smartcard /etc/pam.d/plasmalogin \
           /etc/systemd/system/univ-security.service \
           /usr/share/applications/univ-security.desktop \
           /usr/share/plasma/systemsettings/externalmodules/univ-security.desktop \
           /usr/local/bin/univ-security
sudo rm -rf /var/lib/univ-security
sudo pacman -Rns libfprint-goodix-538d-git fprintd   # follow prompts; restores repo libfprint if needed
# restore vendor PAM: remove overrides above so /usr/lib/pam.d/* applies again
```
