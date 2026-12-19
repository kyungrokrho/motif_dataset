#!/usr/bin/env python3
"""Convert G1 retargets to one unitree_rl_mjlab tracking motion file.

Each input is a retargeted clip with a 36-value qpos (root position, root
quaternion wxyz, 29 joints) and its frame rate. From 60-value clips the 12
finger joints after each arm (values 29-40 and 48-59) are dropped. Every clip is resampled to 50 Hz
(linear for positions and joints, SLERP for the root rotation), velocities are
finite differences, and body states come from MuJoCo forward kinematics on the
G1 model of unitree_rl_mjlab. The clips are concatenated into one NPZ with
clip_starts, clip_lengths and clip_names, which the patched motion command
uses to keep every episode inside one clip.

  python build_motion_bundle.py --xml third_party/unitree_rl_mjlab/src/assets/robots/unitree_g1/xmls/g1.xml \\
      --output outputs/tracking/bundle.npz data/MOTIF/retarget/ours/00561.npz data/MOTIF/retarget/ours/02826.npz
"""
from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clips", type=Path, nargs="+", help="retargeted <motion id>.npz files")
    parser.add_argument("--xml", type=Path, required=True, help="29-DoF G1 MJCF of unitree_rl_mjlab")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=50.0)
    return parser.parse_args()


def body_qpos(qpos: np.ndarray) -> np.ndarray:
    """Root pose and the 29 body joints of a 36- or 60-value qpos."""
    if qpos.ndim == 2 and qpos.shape[1] == 36:
        return qpos
    if qpos.ndim == 2 and qpos.shape[1] == 60:
        return qpos[:, list(range(29)) + list(range(41, 48))]
    raise ValueError(f"expected qpos (T,36) or (T,60), got {qpos.shape}")


def resample_qpos(qpos: np.ndarray, source_fps: float, target_fps: float) -> np.ndarray:
    source_t = np.arange(len(qpos), dtype=np.float64) / source_fps
    target_t = np.arange(round(source_t[-1] * target_fps) + 1, dtype=np.float64) / target_fps
    target_t[-1] = min(target_t[-1], source_t[-1])
    result = np.empty((len(target_t), qpos.shape[1]), dtype=np.float64)
    for column in list(range(3)) + list(range(7, qpos.shape[1])):
        result[:, column] = np.interp(target_t, source_t, qpos[:, column])
    xyzw = np.concatenate((qpos[:, 4:7], qpos[:, 3:4]), axis=1)
    interp_xyzw = Slerp(source_t, Rotation.from_quat(xyzw))(target_t).as_quat()
    result[:, 3:7] = np.concatenate((interp_xyzw[:, 3:4], interp_xyzw[:, :3]), axis=1)
    return result


def qvel_from_qpos(model: mujoco.MjModel, qpos: np.ndarray, fps: float) -> np.ndarray:
    qvel = np.zeros((len(qpos), model.nv), dtype=np.float64)
    dt = 1.0 / fps
    for frame in range(len(qpos)):
        if frame == 0:
            mujoco.mj_differentiatePos(model, qvel[frame], dt, qpos[frame], qpos[frame + 1])
        elif frame == len(qpos) - 1:
            mujoco.mj_differentiatePos(model, qvel[frame], dt, qpos[frame - 1], qpos[frame])
        else:
            mujoco.mj_differentiatePos(model, qvel[frame], 2.0 * dt, qpos[frame - 1], qpos[frame + 1])
    return qvel


def body_kinematics(model: mujoco.MjModel, qpos: np.ndarray, qvel: np.ndarray):
    data = mujoco.MjData(model)
    frames, bodies = len(qpos), model.nbody - 1
    pos = np.empty((frames, bodies, 3), dtype=np.float32)
    quat = np.empty((frames, bodies, 4), dtype=np.float32)
    lin_vel = np.empty((frames, bodies, 3), dtype=np.float32)
    ang_vel = np.empty((frames, bodies, 3), dtype=np.float32)
    velocity = np.empty(6, dtype=np.float64)
    for frame, (q, v) in enumerate(zip(qpos, qvel, strict=True)):
        data.qpos[:] = q
        data.qvel[:] = v
        mujoco.mj_forward(model, data)
        pos[frame] = data.xpos[1:]
        quat[frame] = data.xquat[1:]
        for body_id in range(1, model.nbody):
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, body_id, velocity, 0)
            ang_vel[frame, body_id - 1] = velocity[:3]
            lin_vel[frame, body_id - 1] = velocity[3:]
    return pos, quat, lin_vel, ang_vel


def convert(model: mujoco.MjModel, path: Path, fps: float) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as source:
        source_qpos = body_qpos(np.asarray(source["qpos"], dtype=np.float64))
        source_fps = float(np.asarray(source["fps"]).reshape(-1)[0])
    qpos = resample_qpos(source_qpos, source_fps, fps)
    qvel = qvel_from_qpos(model, qpos, fps)
    body_pos, body_quat, body_lin_vel, body_ang_vel = body_kinematics(model, qpos, qvel)
    return {
        "joint_pos": qpos[:, 7:].astype(np.float32),
        "joint_vel": qvel[:, 6:].astype(np.float32),
        "body_pos_w": body_pos,
        "body_quat_w": body_quat,
        "body_lin_vel_w": body_lin_vel,
        "body_ang_vel_w": body_ang_vel,
    }


def main() -> None:
    args = parse_args()
    model = mujoco.MjModel.from_xml_path(str(args.xml))
    if model.nq != 36:
        raise ValueError(f"expected the 29-DoF G1 (nq 36), got nq {model.nq}")
    clips = [convert(model, path, args.fps) for path in args.clips]
    lengths = np.asarray([len(clip["joint_pos"]) for clip in clips], dtype=np.int64)
    starts = np.concatenate(([0], np.cumsum(lengths)[:-1])).astype(np.int64)
    bundle = {key: np.concatenate([clip[key] for clip in clips]) for key in clips[0]}
    joint_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(1, model.njnt)]
    body_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(1, model.nbody)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        **bundle,
        fps=np.asarray([args.fps], dtype=np.float64),
        joint_names=np.asarray(joint_names),
        body_names=np.asarray(body_names),
        clip_starts=starts,
        clip_lengths=lengths,
        clip_names=np.asarray([path.stem for path in args.clips]),
    )
    for path, start, length in zip(args.clips, starts, lengths):
        print(f"{path.stem}: frames {start}..{start + length - 1} ({(length - 1) / args.fps:.2f} s)")
    print(f"Saved {args.output}: {len(clips)} clips, {int(lengths.sum())} frames at {args.fps:g} Hz")


if __name__ == "__main__":
    main()
