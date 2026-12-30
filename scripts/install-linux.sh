#!/usr/bin/env bash
# UNIV SECURITY — Linux/KDE installer (reference implementation for Plasma 6.7/6.8 PAM)
# Run from the repository root: sudo scripts/install-linux.sh [target-user]
# SAFETY: backs up PAM/KDE config; NEVER touches account passwords, sudo or polkit stacks.
set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then echo "Run as root: sudo $0 [username]" >&2; exit 1; fi
ROOT="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
TARGET_USER="${1:-${SUDO_USER:-$(logname 2>/dev/null || echo root)}}"
TARGET_HOME="$(getent passwd "$TARGET_USER" | cut -d: -f6)"
TS="$(date +%Y%m%d-%H%M%S)"
BK="$TARGET_HOME/univ-security-backups/install-$TS"
mkdir -p "$BK/etc-pam" "$BK/plasma"
cp -a /etc/pam.d "$BK/etc-pam/" 2>/dev/null || true
cp -a "$TARGET_HOME/.config/kscreenlockerrc" "$BK/plasma/" 2>/dev/null || true
echo "$BK" > "$TARGET_HOME/univ-security-backups/LATEST_INSTALL"

echo "== 1. Python dependencies (expects .venv next to repo) =="
if [ ! -x "$ROOT/.venv/bin/python" ]; then
  echo "Create the venv first: cd $ROOT && uv venv --system-site-packages --python /usr/bin/python3 .venv && uv pip install --python .venv/bin/python numpy opencv-python-headless onnxruntime openvino pillow cryptography" >&2
  exit 1
fi
# GPU acceleration: Intel OpenVINO needs the Intel GPU compute runtime for
# Iris Xe / Arc iGPU acceleration. Install it if pacman is available.
if command -v pacman >/dev/null 2>&1; then
  pacman -Q intel-compute-runtime level-zero-loader >/dev/null 2>&1 || \
    echo "Tip: run 'sudo pacman -S intel-compute-runtime level-zero-loader' for Intel iGPU acceleration"
elif command -v apt-get >/dev/null 2>&1; then
  echo "Tip: install Intel GPU compute runtime: sudo apt-get install intel-compute-runtime intel-level-zero-gpu"
fi
if [ ! -f "$ROOT/models/yunet.onnx" ] || [ ! -f "$ROOT/models/arcface_mbf.onnx" ] || [ ! -f "$ROOT/models/minifasnet_v2.onnx" ] || [ ! -f "$ROOT/models/face_mesh.onnx" ]; then
  echo "Missing face models (including live 3D face_mesh.onnx). See $ROOT/models/README.md" >&2
  exit 1
fi

echo "== 2. Build and install PAM module =="
mkdir -p "$ROOT/build"
gcc -O2 -Wall -Wextra -fPIC -shared -o "$ROOT/build/pam_lumenid.so" "$ROOT/tools/pam_lumenid.c" -lpam
gcc -O2 -Wall -Wextra -o "$ROOT/build/pam_harness" "$ROOT/tools/pam_harness.c" -lpam
install -m 0644 "$ROOT/build/pam_lumenid.so" /usr/lib/security/pam_lumenid.so

echo "== 3. Install PAM override for lock-screen Facial Scan only =="
install -m 0644 "$ROOT/packaging/pam/kde-smartcard" /etc/pam.d/kde-smartcard
# Boot login (plasmalogin) deliberately keeps the vendor password-only stack:
# running face/fingerprint PAM modules before pam_unix blocks password input until
# every biometric prompt times out, making login appear to "fail by itself".
if [ -f /etc/pam.d/plasmalogin ] && grep -q "UNIV SECURITY" /etc/pam.d/plasmalogin; then
  cp -a /etc/pam.d/plasmalogin "$BK/plasmalogin.univ-security-override" 2>/dev/null || true
  rm -f /etc/pam.d/plasmalogin
fi

echo "== 4. Install and start daemon =="
sed "s#/home/wizzyboypondec/projects/univ-security#$ROOT#g" \
  "$ROOT/packaging/systemd/univ-security.service" > /etc/systemd/system/univ-security.service
systemctl daemon-reload
systemctl enable univ-security.service
systemctl restart univ-security.service

echo "== 5. Launcher + native System Settings KCM page (same window, no separate app entry) =="
ln -sf "$ROOT/bin/univ-security" /usr/local/bin/univ-security
ln -sf "$ROOT/bin/univ-security-lockscreen-light" /usr/local/bin/univ-security-lockscreen-light
# remove stale standalone/external entries if upgrading from an older layout
rm -f /usr/share/applications/univ-security.desktop \
      /usr/share/plasma/systemsettings/externalmodules/univ-security.desktop
cmake -S "$ROOT/kcm" -B "$ROOT/kcm/build" >/dev/null
cmake --build "$ROOT/kcm/build" -j"$(nproc)" >/dev/null
install -m 0755 "$ROOT/kcm/build/kcm_univsecurity.so" \
  /usr/lib/qt6/plugins/plasma/kcms/systemsettings/kcm_univsecurity.so

echo "== 6. KDE config: fingerprint + Facial Scan lock-screen label =="
if id "$TARGET_USER" >/dev/null 2>&1 && command -v kwriteconfig6 >/dev/null; then
  sudo -u "$TARGET_USER" kwriteconfig6 --file kscreenlockerrc --group Authenticators --key Fingerprint true || true
fi
LOCK_QML=/usr/share/plasma/shells/org.kde.plasma.desktop/contents/lockscreen/MainBlock.qml
LOCK_BK_DIR="$TARGET_HOME/univ-security-backups/lockscreen"
if [ -f "$LOCK_QML" ] && grep -q "(or scan your smartcard)" "$LOCK_QML"; then
  mkdir -p "$LOCK_BK_DIR"
  if [ ! -f "$LOCK_BK_DIR/MainBlock.qml.orig" ]; then
    cp -a "$LOCK_QML" "$LOCK_BK_DIR/MainBlock.qml.orig"
    chown "$TARGET_USER:" "$LOCK_BK_DIR" "$LOCK_BK_DIR/MainBlock.qml.orig" 2>/dev/null || true
  fi
  cp -a "$LOCK_QML" "$BK/MainBlock.qml.orig"
  sed -i 's/(or scan your smartcard)/(or use Facial Scan)/' "$LOCK_QML"
fi

echo "== 7. Print Scan dependencies (manual/AUR) =="
if ! command -v fprintd-list >/dev/null; then
  echo "Install fprintd + libfprint driver: sudo pacman -S fprintd; yay -S libfprint-goodix-538d-git (for Goodix 538d)"
fi

echo "== Done. Backups: $BK =="
echo "Next: open 'univ-security gui' or System Settings → System Administration → UNIV SECURITY."
echo "Rollback at any time: sudo $ROOT/scripts/rollback.sh"
