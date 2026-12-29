#!/usr/bin/env bash
# UNIV SECURITY — emergency rollback: restores PAM overrides / disables biometric daemon.
# Does NOT touch your account password, sudo, or polkit.
set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then
  echo "Run as root: sudo $0" >&2
  exit 1
fi

LATEST_FILE="/home/${SUDO_USER:-wizzyboypondec}/univ-security-backups/LATEST_PHASE0"
BACKUP=""
if [ -f "$LATEST_FILE" ]; then
  BACKUP="$(cat "$LATEST_FILE")"
  [ -d "$BACKUP/pre-pam-install" ] && BACKUP="$BACKUP/pre-pam-install"
fi

echo "== disabling univ-security daemon =="
systemctl disable --now univ-security 2>/dev/null || true

echo "== removing managed PAM overrides =="
rm -f /etc/pam.d/kde-smartcard
if [ -f /etc/pam.d/plasmalogin ] && grep -q "UNIV SECURITY" /etc/pam.d/plasmalogin; then
  rm -f /etc/pam.d/plasmalogin
fi
if [ -n "${BACKUP:-}" ] && [ -d "$BACKUP" ]; then
  [ -f "$BACKUP/kde-smartcard" ] && cp -a "$BACKUP/kde-smartcard" /etc/pam.d/kde-smartcard
fi

echo "== restoring user kscreenlockerrc backup if present =="
USER_HOME="/home/${SUDO_USER:-wizzyboypondec}"
ORIG_BK="$(cat "$LATEST_FILE" 2>/dev/null || true)"
if [ -n "$ORIG_BK" ] && [ -f "$ORIG_BK/kscreenlockerrc" ] && [ -d "$USER_HOME/.config" ]; then
  cp -a "$ORIG_BK/kscreenlockerrc" "$USER_HOME/.config/kscreenlockerrc"
  chown "${SUDO_USER:-wizzyboypondec}:" "$USER_HOME/.config/kscreenlockerrc" 2>/dev/null || true
fi

echo "== done. Vendor /usr/lib/pam.d stacks are now authoritative again. Password always works. =="
