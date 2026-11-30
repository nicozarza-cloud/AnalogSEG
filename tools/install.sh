#!/usr/bin/env bash
# Copy built .ofx.bundle(s) into the system OFX plugin dir. Resolve must be restarted afterwards.
# One-time setup (needs sudo) so later installs don't:
#   sudo mkdir -p /usr/OFX/Plugins/<Name>.ofx.bundle && sudo chown -R $USER /usr/OFX/Plugins/<Name>.ofx.bundle
set -euo pipefail
BUILD=${BUILD:-"$(dirname "$0")/../build"}
if [[ "$(uname)" == Darwin ]]; then DEST=/Library/OFX/Plugins; else DEST=/usr/OFX/Plugins; fi
for b in "${@:-AnalogSEG}"; do
  src="$BUILD/$b.ofx.bundle"
  [[ -d "$src" ]] || { echo "missing $src"; exit 1; }
  mkdir -p "$DEST/$b.ofx.bundle"
  cp -r "$src/." "$DEST/$b.ofx.bundle/"
  echo "installed $DEST/$b.ofx.bundle"
done
echo "Restart DaVinci Resolve to reload the plugin."
