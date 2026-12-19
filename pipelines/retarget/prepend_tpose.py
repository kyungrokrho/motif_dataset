#!/usr/bin/env python3
"""Prepend a T-pose-to-first-frame transition to a MOTIF SMPL-X clip.

The transition frames scale every axis-angle pose parameter linearly from
zero (the neutral T-pose) to its value in the first captured frame, which
follows the rotation geodesic for each joint. Root translation is held at
its first captured value. GMR then starts from an easy target and reaches
the first captured pose through nearby solutions.

  python prepend_tpose.py --input data/MOTIF/smplx/00001.npz --output out/reference/00001.npz --frames 10
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import smplx
import torch

import paths


# Stored joints are +X right, +Y forward, +Z up. Row vectors: data = model @ C.
C_MODEL_TO_DATA = np.array(
    [[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float32,
)
POSE_KEYS = (
    "global_orient", "body_pose", "jaw_pose", "leye_pose", "reye_pose",
    "left_hand_pose", "right_hand_pose",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=10, help="transition length at the clip frame rate")
    parser.add_argument("--smplx-models", type=Path, default=paths.SMPLX_MODELS,
                        help="folder that contains smplx/SMPLX_NEUTRAL.npz")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def clip_metadata(data: dict[str, np.ndarray]) -> dict:
    metadata = {"fps": 30.0, "gender": "neutral"}
    if "metadata" in data:
        metadata.update(json.loads(str(np.asarray(data["metadata"]).item())))
    return metadata


def recompute_joints(data: dict[str, np.ndarray], models: Path, gender: str, device: str) -> np.ndarray:
    model = smplx.create(
        str(models), model_type="smplx", gender=gender, ext="npz",
        num_betas=len(data["betas"]), use_pca=False, flat_hand_mean=True, batch_size=1,
    ).to(device).eval()
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(data["transl"]), 256):
            stop = min(start + 256, len(data["transl"]))
            count = stop - start
            kwargs = {
                key: torch.as_tensor(data[key][start:stop], dtype=torch.float32, device=device)
                for key in (*POSE_KEYS, "transl")
            }
            kwargs["betas"] = torch.as_tensor(
                data["betas"], dtype=torch.float32, device=device,
            )[None].expand(count, -1)
            kwargs["expression"] = torch.zeros(
                (count, model.num_expression_coeffs), dtype=torch.float32, device=device,
            )
            joints = model(**kwargs, return_verts=False).joints[:, :55]
            chunks.append((joints.cpu().numpy() @ C_MODEL_TO_DATA).astype(np.float32))
    return np.concatenate(chunks)


def main() -> None:
    args = parse_args()
    if args.frames <= 0:
        raise ValueError("frames must be positive")
    with np.load(args.input, allow_pickle=True) as archive:
        data = {key: archive[key] for key in archive.files}
    metadata = clip_metadata(data)
    original_frames = len(data["transl"])
    alpha = np.arange(args.frames, dtype=np.float32)[:, None] / float(args.frames)

    result: dict[str, np.ndarray] = {}
    for key in POSE_KEYS:
        if key not in data:  # released clips may omit the unused jaw and eye poses
            data[key] = np.zeros((original_frames, 3), dtype=np.float32)
        # The T-pose is zero local rotation. Scaling an axis-angle vector from
        # zero follows the identity-to-target rotation geodesic.
        transition = alpha * np.asarray(data[key][0], dtype=np.float32)[None]
        result[key] = np.concatenate((transition, data[key]), axis=0).astype(np.float32)
    # Keep the root at the original first-frame location while the pose unfolds.
    transition_translation = np.repeat(data["transl"][0:1], args.frames, axis=0)
    result["transl"] = np.concatenate((transition_translation, data["transl"]), axis=0).astype(np.float32)
    result["betas"] = np.asarray(data["betas"], dtype=np.float32).copy()

    metadata.update(
        frames=original_frames + args.frames,
        original_frames=original_frames,
        prepended_tpose_transition_frames=args.frames,
        prepended_tpose_transition_seconds=args.frames / float(metadata["fps"]),
        prepended_tpose_interpolation=(
            "axis-angle identity-to-first-frame geodesic; root translation held at first frame"
        ),
        original_input=str(args.input.resolve()),
    )
    result["joints"] = recompute_joints(result, args.smplx_models, str(metadata["gender"]), args.device)

    # The first original frame must be unchanged after the prepended transition.
    pose_error = max(
        float(np.max(np.abs(result[key][args.frames] - data[key][0])))
        for key in (*POSE_KEYS, "transl")
    )
    original_joint_error = float(
        np.max(np.linalg.norm(result["joints"][args.frames] - data["joints"][0], axis=1))
    )
    metadata["first_original_pose_max_abs_error"] = pose_error
    metadata["first_original_joint_max_error_m"] = original_joint_error
    result["metadata"] = np.array(json.dumps(metadata))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **result)
    print(json.dumps({
        "output": str(args.output.resolve()),
        "frames": len(result["transl"]),
        "transition_frames": args.frames,
        "first_original_pose_max_abs_error": pose_error,
        "first_original_joint_max_error_m": original_joint_error,
    }, indent=2))


if __name__ == "__main__":
    main()
