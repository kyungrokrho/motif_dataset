#!/usr/bin/env bash
# Fetch supermimic_vibed at the revision used for MOTIF and apply the patch
# that adds on-demand reference kinematics, termination reasons and
# per-term logging. Isaac Lab and the G1 model are then installed as the
# README of supermimic_vibed describes (tools/setup.sh, tools/download_data.sh).
#
#   github.com/zita-ch/supermimic_vibed   MIT
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEST="${SUPERMIMIC_ROOT:-$HERE/third_party/supermimic_vibed}"

if [ -d "$DEST/.git" ]; then
  echo "already present: $DEST"
  exit 0
fi
git clone https://github.com/zita-ch/supermimic_vibed.git "$DEST"
git -C "$DEST" checkout --quiet 2a26b2f8c4d616e16361a616fe659c7d4acdf317
git -C "$DEST" apply "$HERE/supermimic.patch"
echo "patched checkout: $DEST"
