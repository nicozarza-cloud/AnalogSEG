#!/usr/bin/env bash
# Install built .ofx.bundle(s) into the system OFX plugin dir. Restart Resolve afterwards.
# The binary is replaced by rename (never overwritten in place) so a running Resolve
# that has the old one mapped doesn't crash.
# One-time setup (needs sudo) so later installs don't:
#   sudo mkdir -p /usr/OFX/Plugins/<Name>.ofx.bundle && sudo chown -R $USER /usr/OFX/Plugins/<Name>.ofx.bundle
set -euo pipefail
BUILD=${BUILD:-"$(dirname "$0")/../build"}
if [[ "$(uname)" == Darwin ]]; then DEST=/Library/OFX/Plugins; else DEST=/usr/OFX/Plugins; fi
for b in "${@:-AnalogSEG}"; do
  src="$BUILD/$b.ofx.bundle"
  [[ -d "$src" ]] || { echo "missing $src"; exit 1; }
  (cd "$src" && find . -type f) | while read -r f; do
    mkdir -p "$(dirname "$DEST/$b.ofx.bundle/$f")"
    cp "$src/$f" "$DEST/$b.ofx.bundle/$f.tmp.$$"
    mv -f "$DEST/$b.ofx.bundle/$f.tmp.$$" "$DEST/$b.ofx.bundle/$f"
  done
  echo "installed $DEST/$b.ofx.bundle"
done
if [[ "$(uname)" == Darwin ]]; then RESOLVE_PROC="DaVinci Resolve.app/Contents/MacOS/Resolve"; else RESOLVE_PROC=/opt/resolve/bin/resolve; fi
pgrep -f "$RESOLVE_PROC" >/dev/null && echo "Resolve is running: restart it to load the new build." || true
