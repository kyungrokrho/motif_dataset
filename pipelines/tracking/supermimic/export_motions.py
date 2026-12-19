#!/usr/bin/env python3
"""Export G1 retargets as a SuperMimic motion library.

SuperMimic reads one CSV per clip at 30 Hz: root position, root quaternion
(x, y, z, w), then the 29 joint angles in Unitree order. The retargets store
the MuJoCo free-joint quaternion as (w, x, y, z). The 60-value clips also
hold 12 finger joints after each arm (values 29-40 and 48-59), which are
dropped here.

  python export_motions.py --source data/MOTIF/retarget/ours --output outputs/tracking/ours_csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True, help="folder of retargeted <motion id>.npz clips")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ids", nargs="*", help="motion IDs; default is every clip in --source")
    return parser.parse_args()


def body_qpos(qpos: np.ndarray) -> np.ndarray:
    """Root pose and the 29 body joints of a 36- or 60-value qpos."""
    if qpos.ndim == 2 and qpos.shape[1] == 36:
        return qpos
    if qpos.ndim == 2 and qpos.shape[1] == 60:
        return qpos[:, list(range(29)) + list(range(41, 48))]
    raise ValueError(f"expected qpos (T,36) or (T,60), got {qpos.shape}")


def main() -> None:
    args = parse_args()
    source_root = args.source.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    motion_ids = args.ids or [path.stem for path in sorted(source_root.glob("*.npz"))]
    manifest = []
    for index, motion_id in enumerate(motion_ids, start=1):
        source = source_root / f"{motion_id}.npz"
        with np.load(source, allow_pickle=True) as archive:
            qpos = body_qpos(np.asarray(archive["qpos"], dtype=np.float64))
            fps = float(np.asarray(archive["fps"]).reshape(-1)[0])
        if abs(fps - 30.0) > 1e-6 or not np.isfinite(qpos).all():
            raise ValueError(f"invalid fps/data for {motion_id}: fps={fps}")
        quat_xyzw = qpos[:, [4, 5, 6, 3]]
        quat_xyzw /= np.linalg.norm(quat_xyzw, axis=1, keepdims=True)
        data = np.concatenate((qpos[:, :3], quat_xyzw, qpos[:, 7:]), axis=1)
        destination = output / f"{motion_id}.csv"
        np.savetxt(destination, data, delimiter=",", fmt="%.10g")
        manifest.append({
            "motion_id": motion_id,
            "frames": len(qpos),
            "fps": fps,
            "duration_s": (len(qpos) - 1) / fps,
            "source": str(source),
        })
        if index % 250 == 0 or index == len(motion_ids):
            print(f"export progress: {index}/{len(motion_ids)} clips", flush=True)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"exported {len(manifest)} clips ({sum(item['frames'] for item in manifest)} frames) to {output}")


if __name__ == "__main__":
    main()
