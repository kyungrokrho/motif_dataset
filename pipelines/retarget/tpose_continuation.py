#!/usr/bin/env python3
"""Retarget one MOTIF SMPL-X clip with T-pose continuation (the released `ours` body).

Three steps: prepend a short T-pose-to-first-frame transition to the SMPL-X
clip (prepend_tpose.py), solve the extended clip with GMR (gmr_body.py), and
drop the transition frames from the result. The default adds a posture cost
of 3 toward the previous solved pose, which is the `V` variant of the paper.
ground_clips.py applies the final clip-level floor offset.

  python tpose_continuation.py --input repaired_smplx/00001.npz --output out/work/ours_body/00001.npz

The sole-floor and stance-foot costs are optional. The floor cost needs the
floor height that the robot's soles reach in a result solved without it:

  python tpose_continuation.py --input repaired_smplx/00001.npz --output out/v_floor/00001.npz \\
      --foot-floor-cost 1000 --floor-from out/work/ours_body/00001.npz
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import mujoco
import numpy as np

import paths


HERE = Path(__file__).resolve().parent
# Four collision-sphere centers in each ankle-roll body and their radius,
# the same points the patched GMR solver uses for its floor cost.
SOLE_POINTS = np.array([
    [-0.05, 0.025, -0.03], [-0.05, -0.025, -0.03],
    [0.12, 0.03, -0.03], [0.12, -0.03, -0.03],
])
SOLE_RADIUS = 0.005


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True, help="SMPL-X clip (.npz), repaired where needed")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=10, help="T-pose transition length")
    parser.add_argument("--temporal-smoothness-cost", type=float, default=3.0)
    parser.add_argument("--foot-floor-cost", type=float, default=0.0)
    parser.add_argument("--foot-sticking-cost", type=float, default=0.0)
    parser.add_argument("--floor-from", type=Path,
                        help="body motion of the same clip solved without the floor cost; required with --foot-floor-cost")
    parser.add_argument("--foot-contact-ignore-prefix-frames", type=int, default=0)
    parser.add_argument("--model-xml", type=Path, default=paths.GMR_G1_XML)
    parser.add_argument("--smplx-models", type=Path, default=paths.SMPLX_MODELS)
    parser.add_argument("--gmr-root", type=Path, default=paths.GMR_ROOT)
    parser.add_argument("--device", default=None, help="device for the SMPL-X forward pass, such as cuda:0 or cpu")
    parser.add_argument("--keep-reference", type=Path, help="also save the extended SMPL-X clip here")
    return parser.parse_args()


def estimate_floor_height(model_xml: Path, baseline: Path) -> float:
    """Median sole bottom of the baseline result over its source-contact frames."""
    model = mujoco.MjModel.from_xml_path(str(model_xml))
    data = mujoco.MjData(model)
    ankles = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_ankle_roll_link")
        for side in ("left", "right")
    ]
    with np.load(baseline, allow_pickle=True) as archive:
        qpos = np.asarray(archive["qpos"], dtype=np.float64)
        contact = np.asarray(archive["foot_floor_sequence"], dtype=bool)
    frames = min(len(qpos), len(contact))
    bottoms, all_bottoms = [], []
    for frame in range(frames):
        data.qpos[:] = qpos[frame]
        mujoco.mj_kinematics(model, data)
        for side, body_id in enumerate(ankles):
            centers = data.xpos[body_id] + SOLE_POINTS @ data.xmat[body_id].reshape(3, 3).T
            sole_bottom = float(np.min(centers[:, 2] - SOLE_RADIUS))
            all_bottoms.append(sole_bottom)
            if contact[frame, side]:
                bottoms.append(sole_bottom)
    if not bottoms:
        # A few very short clips have no source-contact frame. Use the lower
        # envelope of the baseline soles for them.
        return float(np.percentile(all_bottoms, 1.0))
    return float(np.median(bottoms))


def run(command: list[str]) -> None:
    environment = os.environ.copy()
    environment.update(PYTHONUNBUFFERED="1", TQDM_DISABLE="1")
    subprocess.run(command, cwd=HERE, env=environment, check=True)


def main() -> None:
    args = parse_args()
    if args.foot_floor_cost > 0.0 and args.floor_from is None:
        raise SystemExit("--foot-floor-cost needs --floor-from")
    floor = estimate_floor_height(args.model_xml, args.floor_from) if args.foot_floor_cost > 0.0 else None

    with np.load(args.input, allow_pickle=True) as archive:
        frames = len(archive["transl"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="tpose-continuation-") as temp_dir:
        reference = args.keep_reference or Path(temp_dir) / f"{args.input.stem}_reference.npz"
        raw = Path(temp_dir) / f"{args.input.stem}_with_transition.npz"
        prepend = [
            sys.executable, str(HERE / "prepend_tpose.py"), "--input", str(args.input),
            "--output", str(reference), "--frames", str(args.frames),
            "--smplx-models", str(args.smplx_models),
        ]
        if args.device:
            prepend += ["--device", args.device]
        run(prepend)
        solve = [
            sys.executable, str(HERE / "gmr_body.py"), "--input", str(reference), "--output", str(raw),
            "--gmr-root", str(args.gmr_root), "--smplx-models", str(args.smplx_models),
            "--initial-frame-warmup-iterations", "5",
            "--temporal-smoothness-cost", str(args.temporal_smoothness_cost),
            "--foot-floor-cost", str(args.foot_floor_cost),
            "--foot-sticking-cost", str(args.foot_sticking_cost),
            "--foot-contact-ignore-prefix-frames", str(args.foot_contact_ignore_prefix_frames),
        ]
        if floor is not None:
            solve += ["--foot-floor-height", str(floor)]
        run(solve)

        with np.load(raw, allow_pickle=True) as archive:
            payload = {}
            for key in archive.files:
                value = archive[key]
                if value.ndim > 0 and value.shape[0] == frames + args.frames:
                    value = value[args.frames:]
                payload[key] = value
    if payload["qpos"].shape != (frames, 36) or not np.isfinite(payload["qpos"]).all():
        raise RuntimeError(f"{args.input.name}: unexpected result shape {payload['qpos'].shape}")
    payload.update(
        input_path=np.array(str(args.input.resolve())),
        prepended_transition_frames=np.array(args.frames),
        prepended_transition_trimmed=np.array(True),
        estimated_floor_height=np.array(np.nan if floor is None else floor),
    )
    partial = args.output.with_suffix(".partial.npz")
    np.savez_compressed(partial, **payload)
    os.replace(partial, args.output)
    print(f"Saved {frames} frames to {args.output}")


if __name__ == "__main__":
    main()
