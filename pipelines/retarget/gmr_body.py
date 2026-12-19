#!/usr/bin/env python3
"""Retarget one MOTIF SMPL-X clip to the 29-DoF Unitree G1 with GMR.

The clip is solved frame by frame with GMR's two-stage differential IK. The
first target is solved several extra times before the recorded frame-zero
solve. With the patched GMR checkout (see setup_third_party.sh) the solver
also accepts a posture cost toward the previous solved pose and optional
sole-floor and stance-foot costs. All three are off by default, which gives
the released `gmr` body motion.

  python gmr_body.py --input data/MOTIF/smplx/00001.npz --output out/gmr_body/00001.npz
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from tqdm import tqdm

import paths


# SMPL-X model axes (+X left, +Y up, +Z forward) to the robot world
# (+X forward, +Y left, +Z up).
SMPL_TO_DATASET_UP = np.array(
    [[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float64,
)
SMPL_TO_DATASET = Rotation.from_euler("z", -90.0, degrees=True).as_matrix() @ SMPL_TO_DATASET_UP


def transform_human_frame_to_dataset_axes(frame: dict) -> dict:
    transformed = {}
    for body_name, (position, quaternion) in frame.items():
        world_rotation = Rotation.from_quat(quaternion, scalar_first=True).as_matrix()
        transformed[body_name] = (
            SMPL_TO_DATASET @ np.asarray(position, dtype=np.float64),
            Rotation.from_matrix(SMPL_TO_DATASET @ world_rotation).as_quat(scalar_first=True),
        )
    return transformed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True, help="MOTIF SMPL-X clip (.npz)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gmr-root", type=Path, default=paths.GMR_ROOT)
    parser.add_argument("--smplx-models", type=Path, default=paths.SMPLX_MODELS,
                        help="folder that contains smplx/SMPLX_NEUTRAL.npz")
    parser.add_argument("--robot", default="unitree_g1")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--initial-frame-warmup-iterations", type=int, default=5)
    parser.add_argument("--temporal-smoothness-cost", type=float, default=0.0)
    parser.add_argument("--foot-floor-cost", type=float, default=0.0)
    parser.add_argument("--foot-sticking-cost", type=float, default=0.0)
    parser.add_argument("--foot-floor-height", type=float, default=0.0)
    parser.add_argument("--foot-contact-height", type=float, default=0.02)
    parser.add_argument("--foot-sticking-step", type=float, default=0.01)
    parser.add_argument("--foot-sticking-min-frames", type=int, default=3)
    parser.add_argument("--foot-contact-ignore-prefix-frames", type=int, default=0)
    return parser.parse_args()


def keep_minimum_runs(mask: np.ndarray, minimum: int) -> np.ndarray:
    """Remove short true islands from a boolean contact sequence."""
    if minimum <= 1:
        return mask.copy()
    output = np.zeros_like(mask, dtype=bool)
    changes = np.diff(np.r_[False, mask, False].astype(np.int8))
    starts = np.flatnonzero(changes == 1)
    stops = np.flatnonzero(changes == -1)
    for start, stop in zip(starts, stops):
        if stop - start >= minimum:
            output[start:stop] = True
    return output


def foot_sequences(human_frames: list[dict], args: argparse.Namespace):
    """Detect near-floor contact and low-XY-velocity stance intervals."""
    floor_by_side, sticking_by_side = [], []
    start = min(max(0, args.foot_contact_ignore_prefix_frames), len(human_frames))
    if start == len(human_frames):
        raise ValueError("foot-contact-ignore-prefix-frames removes every frame")
    for side in ("left", "right"):
        position = np.asarray([frame[f"{side}_foot"][0] for frame in human_frames])
        # A percentile is robust to a single bad low sample while keeping a
        # height-from-floor contact definition.
        floor_reference = float(np.percentile(position[start:, 2], 1.0))
        floor = position[:, 2] <= floor_reference + args.foot_contact_height
        floor[:start] = False
        xy_step = np.r_[np.inf, np.linalg.norm(np.diff(position[:, :2], axis=0), axis=1)]
        sticking = floor & (xy_step <= args.foot_sticking_step)
        sticking = keep_minimum_runs(sticking, args.foot_sticking_min_frames)
        floor_by_side.append(floor)
        sticking_by_side.append(sticking)
    return np.stack(floor_by_side, axis=1), np.stack(sticking_by_side, axis=1)


def clip_metadata(source) -> dict:
    """Frame rate and gender of a clip. Released clips are 30 Hz and neutral."""
    metadata = {"fps": 30.0, "gender": "neutral"}
    if "metadata" in source.files:
        metadata.update(json.loads(str(np.asarray(source["metadata"]).item())))
    return metadata


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(args.gmr_root))
    from general_motion_retargeting import GeneralMotionRetargeting
    from general_motion_retargeting.params import ROBOT_XML_DICT
    from general_motion_retargeting.utils.smpl import get_smplx_data_offline_fast, load_smplx_file

    with np.load(args.input, allow_pickle=True) as source:
        metadata = clip_metadata(source)
        source_data = {key: source[key] for key in source.files}

    with tempfile.TemporaryDirectory(prefix="gmr-smplx-") as temp_dir:
        converted_path = Path(temp_dir) / args.input.name
        np.savez_compressed(
            converted_path,
            pose_body=source_data["body_pose"],
            root_orient=source_data["global_orient"],
            trans=source_data["transl"],
            betas=source_data["betas"],
            gender=np.array(metadata["gender"]),
            mocap_frame_rate=np.array(float(metadata["fps"])),
        )
        smplx_data, body_model, smplx_output, human_height = load_smplx_file(
            converted_path, args.smplx_models,
        )
        human_frames, aligned_fps = get_smplx_data_offline_fast(
            smplx_data, body_model, smplx_output, tgt_fps=30,
        )
        human_frames = [transform_human_frame_to_dataset_axes(frame) for frame in human_frames]

    if args.max_frames > 0:
        human_frames = human_frames[: args.max_frames]
    retargeter = GeneralMotionRetargeting(
        actual_human_height=float(human_height),
        src_human="smplx",
        tgt_robot=args.robot,
        verbose=False,
        temporal_smoothness_cost=args.temporal_smoothness_cost,
        foot_floor_cost=args.foot_floor_cost,
        foot_sticking_cost=args.foot_sticking_cost,
        foot_floor_height=args.foot_floor_height,
    )
    for _ in range(args.initial_frame_warmup_iterations):
        retargeter.retarget(human_frames[0])
    floor_sequence, sticking_sequence = foot_sequences(human_frames, args)
    qpos = np.asarray([
        retargeter.retarget(
            frame,
            foot_floor=tuple(floor_sequence[index]),
            foot_sticking=tuple(sticking_sequence[index]),
        )
        for index, frame in enumerate(tqdm(human_frames, desc="GMR body"))
    ], dtype=np.float64)

    # Stored SMPL-X joints are +X right, +Y forward, +Z up. Rotate them into
    # the robot world so later stages can read the fingers.
    human_joints = np.asarray(source_data["joints"], dtype=np.float64)[: len(qpos)]
    human_joints = human_joints[..., [1, 0, 2]]
    human_joints[..., 1] *= -1.0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        qpos=qpos,
        human_joints=human_joints,
        fps=np.array(float(aligned_fps)),
        input_path=np.array(str(args.input.resolve())),
        robot_xml=np.array(str(Path(ROBOT_XML_DICT[args.robot]).resolve())),
        retargeting_method=np.array("GMR"),
        gmr_robot=np.array(args.robot),
        actual_human_height=np.array(float(human_height)),
        input_axis_transform=np.array("x=-x_smpl,y=z_smpl,z=y_smpl; yaw_alignment=-90deg"),
        initial_frame_warmup_iterations=np.array(args.initial_frame_warmup_iterations),
        temporal_smoothness_cost=np.array(args.temporal_smoothness_cost),
        foot_floor_cost=np.array(args.foot_floor_cost),
        foot_sticking_cost=np.array(args.foot_sticking_cost),
        foot_floor_height=np.array(args.foot_floor_height),
        foot_contact_height=np.array(args.foot_contact_height),
        foot_sticking_step=np.array(args.foot_sticking_step),
        foot_sticking_min_frames=np.array(args.foot_sticking_min_frames),
        foot_contact_ignore_prefix_frames=np.array(args.foot_contact_ignore_prefix_frames),
        foot_floor_sequence=floor_sequence,
        foot_sticking_sequence=sticking_sequence,
    )
    print(f"Saved {len(qpos)} frames to {args.output}")


if __name__ == "__main__":
    main()
