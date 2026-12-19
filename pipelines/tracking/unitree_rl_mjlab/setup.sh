#!/usr/bin/env bash
# Fetch unitree_rl_mjlab at the revision used for MOTIF and apply the
# multi-clip patch. Install it afterwards as its own README describes.
#
#   github.com/unitreerobotics/unitree_rl_mjlab
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEST="${UNITREE_RL_MJLAB_ROOT:-$HERE/third_party/unitree_rl_mjlab}"

if [ -d "$DEST/.git" ]; then
  echo "already present: $DEST"
  exit 0
fi
git clone https://github.com/unitreerobotics/unitree_rl_mjlab.git "$DEST"
git -C "$DEST" checkout --quiet 1425b15f73bd4095f0df53709d7c389c3eb9e790
git -C "$DEST" apply "$HERE/unitree_rl_mjlab.patch"
echo "patched checkout: $DEST"
