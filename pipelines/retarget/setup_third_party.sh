#!/usr/bin/env bash
# Fetch the third-party code the retargeting scripts call, at the revisions
# used for the MOTIF release, and apply the patches in patches/.
#
#   GMR       github.com/YanjieZe/GMR                              MIT
#   Holosoma  github.com/amazon-far/holosoma                       Apache-2.0
#   Inspire   github.com/imaxwel/inspire_rh56_hand_description     see README
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEST="${MOTIF_THIRD_PARTY:-$HERE/third_party}"
mkdir -p "$DEST"

fetch() {  # name url revision [patch]
  local name=$1 url=$2 revision=$3 patch=${4:-}
  if [ -d "$DEST/$name/.git" ]; then
    echo "$name: already present in $DEST/$name"
    return
  fi
  git clone "$url" "$DEST/$name"
  git -C "$DEST/$name" checkout --quiet "$revision"
  if [ -n "$patch" ]; then
    git -C "$DEST/$name" apply "$HERE/patches/$patch"
    echo "$name: applied patches/$patch"
  fi
}

fetch GMR https://github.com/YanjieZe/GMR.git \
  bb1bbe40774794fceb2a7c579a3464a28e68c844 gmr.patch
fetch holosoma https://github.com/amazon-far/holosoma.git \
  470fd786d925a0453f1fb9f8f74bcaa053f079fb holosoma.patch
fetch inspire_rh56_hand_description https://github.com/imaxwel/inspire_rh56_hand_description.git \
  39bfca04a69912e6561628156d1c63e37698eb75

echo "Third-party checkouts are in $DEST"
