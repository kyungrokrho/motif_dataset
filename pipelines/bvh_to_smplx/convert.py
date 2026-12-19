#!/usr/bin/env python3
"""Map MOTIF BVH joint rotations directly to neutral SMPL-X with betas=0.

No optimization, smoothing, temporal interpolation, scale fitting, ground
correction, or contact correction is applied. The operations are coordinate
conversion, hierarchy-aware rotation mapping, static pelvis-origin alignment,
and, for input above the output rate, dropping frames (60 Hz to 30 Hz keeps
every second frame).

  python convert.py --bvh-dir data/MOTIF/bvh --output-dir outputs/smplx 00001 00002
  python convert.py --bvh-dir data/MOTIF/bvh --output-dir outputs/smplx --all
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import bvh


REPO = Path(__file__).resolve().parents[2]
# smplx.create() expects <models>/smplx/SMPLX_NEUTRAL.npz.
MODEL_ROOT = REPO / "models"

# Column-vector transform: SMPL-X = C @ BVH.
# BVH: +X right, +Y forward, +Z up.  SMPL-X: +X left, +Y up, +Z forward.
C_BVH_TO_SMPLX = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])

# SMPL-X's first 55 model joints.  Unmapped jaw and eyes remain identity.
TARGET_TO_SOURCE = {
    0: "Hips",
    1: "LeftUpLeg", 2: "RightUpLeg", 3: "Spine",
    4: "LeftLeg", 5: "RightLeg", 6: "Spine1",
    7: "LeftFoot", 8: "RightFoot", 9: "Spine3",
    10: "LeftToeBase", 11: "RightToeBase", 12: "Neck1",
    13: "LeftShoulder", 14: "RightShoulder", 15: "Head",
    16: "LeftArm", 17: "RightArm", 18: "LeftForeArm", 19: "RightForeArm",
    20: "LeftHand", 21: "RightHand",
}
FINGER_TARGETS = {
    "Left": {"Index": 25, "Middle": 28, "Pinky": 31, "Ring": 34, "Thumb": 37},
    "Right": {"Index": 40, "Middle": 43, "Pinky": 46, "Ring": 49, "Thumb": 52},
}
for side, fingers in FINGER_TARGETS.items():
    for finger, target_start in fingers.items():
        for phalanx in range(1, 4):
            TARGET_TO_SOURCE[target_start + phalanx - 1] = f"{side}Hand{finger}{phalanx}"


def motion_id(text):
    match = re.fullmatch(r"(\d+)(?:\.bvh)?", Path(text).name)
    return match.group(1).zfill(5) if match else None


def find_bvh(identifier, folders):
    if Path(identifier).is_file():
        return Path(identifier).resolve()
    mid = motion_id(identifier)
    if mid is None:
        raise ValueError(f"invalid motion id: {identifier}")
    for folder in folders:
        path = folder / f"{mid}.bvh"
        if path.exists():
            return path
    raise FileNotFoundError(f"motion not found: {mid}")


def global_rotations(motion, chunk_size=2048):
    quaternions = motion["quat"]
    frames, joints = quaternions.shape[:2]
    output = np.empty((frames, joints, 3, 3), dtype=np.float64)
    for start in range(0, frames, chunk_size):
        stop = min(frames, start + chunk_size)
        local = Rotation.from_quat(quaternions[start:stop].reshape(-1, 4)).as_matrix()
        local = local.reshape(stop - start, joints, 3, 3)
        for joint, parent in enumerate(motion["parents"]):
            output[start:stop, joint] = local[:, joint] if parent < 0 else output[start:stop, parent] @ local[:, joint]
    return output


def mapped_axis_angles(motion, target_parents):
    source_index = {name: index for index, name in enumerate(motion["names"])}
    source_global = global_rotations(motion)
    frames = len(source_global)
    target_local = np.broadcast_to(np.eye(3), (frames, 55, 3, 3)).copy()
    for target, source_name in TARGET_TO_SOURCE.items():
        source = source_index[source_name]
        parent_target = int(target_parents[target])
        if parent_target < 0:
            relative = source_global[:, source]
        else:
            parent_source_name = TARGET_TO_SOURCE[parent_target]
            parent_source = source_index[parent_source_name]
            relative = np.swapaxes(source_global[:, parent_source], -1, -2) @ source_global[:, source]
        target_local[:, target] = C_BVH_TO_SMPLX @ relative @ C_BVH_TO_SMPLX.T
    return Rotation.from_matrix(target_local.reshape(-1, 3, 3)).as_rotvec().reshape(frames, 55, 3).astype(np.float32)


def smplx_arguments(axis_angles, translation):
    frames = len(axis_angles)
    zeros3 = np.zeros((frames, 3), dtype=np.float32)
    return {
        "global_orient": axis_angles[:, 0],
        "body_pose": axis_angles[:, 1:22].reshape(frames, -1),
        "jaw_pose": zeros3,
        "leye_pose": zeros3.copy(),
        "reye_pose": zeros3.copy(),
        "left_hand_pose": axis_angles[:, 25:40].reshape(frames, -1),
        "right_hand_pose": axis_angles[:, 40:55].reshape(frames, -1),
        "transl": translation.astype(np.float32),
    }


def forward_joints(model, arguments, device, batch_size):
    import torch

    chunks = []
    frames = len(arguments["transl"])
    with torch.inference_mode():
        for start in range(0, frames, batch_size):
            stop = min(frames, start + batch_size)
            count = stop - start
            tensor_arguments = {
                key: torch.as_tensor(value[start:stop], device=device)
                for key, value in arguments.items()
            }
            tensor_arguments["betas"] = torch.zeros((count, 10), dtype=torch.float32, device=device)
            tensor_arguments["expression"] = torch.zeros((count, 10), dtype=torch.float32, device=device)
            output = model(**tensor_arguments, return_verts=False)
            # Return to the dataset's +Z-up BVH coordinate system (row vectors).
            joints_bvh = output.joints[:, :55].detach().cpu().numpy() @ C_BVH_TO_SMPLX
            chunks.append(joints_bvh.astype(np.float32))
    return np.concatenate(chunks)


def decimate_motion(motion, target_fps):
    source_fps = float(motion["fps"])
    stride = round(source_fps / target_fps)
    if target_fps <= 0 or stride < 1 or not np.isclose(source_fps / stride, target_fps):
        raise ValueError(f"cannot decimate {source_fps:g} Hz to {target_fps:g} Hz without interpolation")
    decimated = motion.copy()
    decimated["quat"] = motion["quat"][::stride]
    decimated["root_pos"] = motion["root_pos"][::stride]
    decimated["fps"] = float(target_fps)
    return decimated, source_fps, stride


def convert_one(path, output_dir, model, pelvis_zero, target_parents, device, batch_size, overwrite, target_fps):
    mid = path.stem
    output_path = output_dir / f"{mid}.npz"
    if output_path.exists() and not overwrite:
        try:
            with np.load(output_path, allow_pickle=False) as archive:
                metadata = json.loads(str(archive["metadata"]))
            if np.isclose(float(metadata["fps"]), target_fps):
                print(f"{mid}: exists at {target_fps:g} Hz")
                return output_path
            print(f"{mid}: replacing existing {metadata['fps']:g} Hz output")
        except (KeyError, ValueError, json.JSONDecodeError):
            print(f"{mid}: replacing output with missing/invalid metadata")
    motion, source_fps, stride = decimate_motion(bvh.load(str(path)), target_fps)
    axis_angles = mapped_axis_angles(motion, target_parents)
    root_smplx = motion["root_pos"] @ C_BVH_TO_SMPLX.T
    translation = root_smplx - pelvis_zero[None]
    arguments = smplx_arguments(axis_angles, translation)
    joints = forward_joints(model, arguments, device, batch_size)
    metadata = {
        "source_bvh": f"{path.parent.name}/{path.name}",
        "fps": float(motion["fps"]),
        "source_fps": source_fps,
        "frames": len(motion["quat"]),
        "model_type": "smplx",
        "gender": "neutral",
        "betas": [0.0] * 10,
        "mapping": "global rotation correspondence to target local hierarchy",
        "temporal_processing": f"decimate every {stride} frame(s): {source_fps:g} Hz -> {target_fps:g} Hz",
        "postprocessing": [],
        "coordinate_output": "BVH dataset coordinates: +X right, +Y forward, +Z up",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        **arguments,
        betas=np.zeros(10, dtype=np.float32),
        joints=joints,
        metadata=np.array(json.dumps(metadata)),
    )
    print(f"{mid}: {len(joints)} frames -> {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("motions", nargs="*", help="motion ids or BVH paths")
    parser.add_argument("--bvh-dir", type=Path, action="append", required=True,
                        help="folder of <motion id>.bvh files; repeat for several folders")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--smplx-models", type=Path, default=MODEL_ROOT,
                        help="folder that contains smplx/SMPLX_NEUTRAL.npz")
    parser.add_argument("--all", action="store_true", help="convert every BVH in the --bvh-dir folders")
    parser.add_argument("--device", default=None, help="such as cuda:0 or cpu; default is CUDA when available")
    parser.add_argument("--fps", type=float, default=30.0, help="output FPS (default: 30)")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.all and args.motions:
        parser.error("use motion arguments or --all, not both")
    if not args.all and not args.motions:
        parser.error("provide at least one motion or use --all")

    import smplx
    import torch

    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    model = smplx.create(
        str(args.smplx_models), model_type="smplx", gender="neutral", ext="npz",
        num_betas=10, use_pca=False, flat_hand_mean=True, batch_size=1,
    ).to(device).eval()
    with torch.inference_mode():
        pelvis_zero = (model.J_regressor @ model.v_template)[0].cpu().numpy()
    target_parents = model.parents[:55].cpu().numpy()
    print(f"device: {device}")
    paths = (
        [path for folder in args.bvh_dir for path in sorted(folder.glob("*.bvh"))]
        if args.all else [find_bvh(identifier, args.bvh_dir) for identifier in args.motions]
    )
    failures = []
    for index, path in enumerate(paths, start=1):
        try:
            convert_one(
                path, args.output_dir, model, pelvis_zero, target_parents, device,
                args.batch_size, args.overwrite, args.fps,
            )
        except Exception as error:
            failures.append((path.stem, str(error)))
            print(f"ERROR {path.stem}: {error}")
        if args.all and (index % 100 == 0 or index == len(paths)):
            print(f"progress: {index}/{len(paths)}, failures={len(failures)}")
    if failures:
        raise RuntimeError(f"{len(failures)} conversion(s) failed: {failures[:10]}")


if __name__ == "__main__":
    main()
