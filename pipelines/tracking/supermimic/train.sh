#!/usr/bin/env bash
# Train one SuperMimic policy on one motion library with the settings of the
# MOTIF comparison: 2,048 environments, 100,000 iterations, seed 0.
#
#   ./train.sh MOTION_DIR RUN_NAME [GPU]
#
# MOTION_DIR is a folder written by export_motions.py. Checkpoints and
# train_log.csv go to <supermimic_vibed>/logs/RUN_NAME. Set PYTHON to the
# interpreter of the Isaac Lab environment; extra environment variables such
# as ISAACLAB_PATH are passed through.
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "usage: $0 MOTION_DIR RUN_NAME [GPU]" >&2
  exit 2
fi

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${SUPERMIMIC_ROOT:-$HERE/third_party/supermimic_vibed}"
MOTION_DIR="$(realpath "$1")"
RUN=$2
GPU=${3:-0}
PYTHON=${PYTHON:-python}

export ISAACLAB_PATH="${ISAACLAB_PATH:-$ROOT/IsaacLab}"
export CUDA_VISIBLE_DEVICES="$GPU"
export WARP_CACHE_PATH="$ROOT/.cache/warp_gpu${GPU}"
export TORCHINDUCTOR_CACHE_DIR="$ROOT/.cache/inductor_gpu${GPU}"
export PYTHONUNBUFFERED=1

mkdir -p "$ROOT/logs/$RUN" "$WARP_CACHE_PATH" "$TORCHINDUCTOR_CACHE_DIR"
cd "$ROOT"
exec "$PYTHON" supermimic/train.py \
  --motion_dir "$MOTION_DIR" \
  --lazy_ref_bodies \
  --log_dir "$ROOT/logs/$RUN" \
  --num_envs 2048 \
  --buffer_steps 500 \
  --wm_batch 1024 \
  --pi_batch 1024 \
  --iterations 100000 \
  --lr_decay_iters 100000 \
  --ckpt_every 2000 \
  --log_every 50 \
  --seed 0
