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

echo "== installing emergency-off markers (instant PAM/daemon kill switch) =="
mkdir -p /run/univ-security /var/lib/univ-security
date -Iseconds > /run/univ-security.disabled
date -Iseconds > /run/univ-security/disabled
date -Iseconds > /var/lib/univ-security/EMERGENCY_OFF
chmod 0644 /run/univ-security.disabled /run/univ-security/disabled /var/lib/univ-security/EMERGENCY_OFF

echo "== disabling univ-security daemon =="
systemctl disable --now univ-security 2>/dev/null || true

echo "== removing managed PAM overrides =="
if [ -f /etc/pam.d/kde-smartcard ] && grep -q "UNIV SECURITY" /etc/pam.d/kde-smartcard; then
  rm -f /etc/pam.d/kde-smartcard
fi
if [ -f /etc/pam.d/plasmalogin ] && grep -q "UNIV SECURITY" /etc/pam.d/plasmalogin; then
  rm -f /etc/pam.d/plasmalogin
fi
if [ -n "${BACKUP:-}" ] && [ -d "$BACKUP" ]; then
  [ -f "$BACKUP/kde-smartcard" ] && cp -a "$BACKUP/kde-smartcard" /etc/pam.d/kde-smartcard
fi

echo "== restoring KDE lock-screen QML if backed up =="
LOCK_QML=/usr/share/plasma/shells/org.kde.plasma.desktop/contents/lockscreen/MainBlock.qml
LOCK_ORIG="/home/${SUDO_USER:-wizzyboypondec}/univ-security-backups/lockscreen/MainBlock.qml.orig"
if [ -f "$LOCK_ORIG" ] && [ -f "$LOCK_QML" ]; then
  cp -a "$LOCK_ORIG" "$LOCK_QML"
elif [ -f "$LOCK_QML" ] && grep -q "(or use Facial Scan)" "$LOCK_QML"; then
  sed -i 's/(or use Facial Scan)/(or scan your smartcard)/' "$LOCK_QML"
fi

echo "== restoring user kscreenlockerrc backup if present =="
USER_HOME="/home/${SUDO_USER:-wizzyboypondec}"
ORIG_BK="$(cat "$LATEST_FILE" 2>/dev/null || true)"
if [ -n "$ORIG_BK" ] && [ -f "$ORIG_BK/kscreenlockerrc" ] && [ -d "$USER_HOME/.config" ]; then
  cp -a "$ORIG_BK/kscreenlockerrc" "$USER_HOME/.config/kscreenlockerrc"
  chown "${SUDO_USER:-wizzyboypondec}:" "$USER_HOME/.config/kscreenlockerrc" 2>/dev/null || true
fi

echo "== done. Vendor /usr/lib/pam.d stacks are now authoritative again. Password always works. =="
