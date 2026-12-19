#!/usr/bin/env python3
"""Retarget one MOTIF SMPL-X clip to the 29-DoF Unitree G1 with an interaction mesh.

This drives Holosoma's interaction-mesh retargeter (the OmniRetarget
formulation) on a flat floor. Fifteen SMPL-X joints are mapped to robot
links, the mesh also contains a grid of ground points, and each frame is
solved by sequential quadratic programming with joint limits, ground
non-penetration, foot sticking, and self-collision constraints with a
penalized slack. Frame zero starts from a leg IK seed that fits the hip,
knee, and foot positions.

The defaults are the settings of the released `omniretarget` body motion.
The patched Holosoma checkout from setup_third_party.sh is required.

  python interaction_mesh_body.py --input data/MOTIF/smplx/00001.npz --output out/im_body/00001.npz
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

import paths


SMPLX_JOINTS = [
    "Pelvis", "L_Hip", "R_Hip", "Spine1", "L_Knee", "R_Knee", "Spine2",
    "L_Ankle", "R_Ankle", "Spine3", "L_Foot", "R_Foot", "Neck", "L_Collar",
    "R_Collar", "Head", "L_Shoulder", "R_Shoulder", "L_Elbow", "R_Elbow",
    "L_Wrist", "R_Wrist", "Jaw", "L_Eye", "R_Eye", "L_Index1", "L_Index2",
    "L_Index3", "L_Middle1", "L_Middle2", "L_Middle3", "L_Pinky1",
    "L_Pinky2", "L_Pinky3", "L_Ring1", "L_Ring2", "L_Ring3", "L_Thumb1",
    "L_Thumb2", "L_Thumb3", "R_Index1", "R_Index2", "R_Index3", "R_Middle1",
    "R_Middle2", "R_Middle3", "R_Pinky1", "R_Pinky2", "R_Pinky3", "R_Ring1",
    "R_Ring2", "R_Ring3", "R_Thumb1", "R_Thumb2", "R_Thumb3",
]
# Height of the neutral zero-shape SMPL-X body that every MOTIF clip uses.
SMPLX_HEIGHT = 1.66
SELF_COLLISION_TOLERANCE = 2e-3


def initial_base_quaternion(joints: np.ndarray) -> np.ndarray:
    left_hip = joints[0, SMPLX_JOINTS.index("L_Hip")]
    right_hip = joints[0, SMPLX_JOINTS.index("R_Hip")]
    left = left_hip - right_hip
    left[2] = 0.0
    left /= np.linalg.norm(left) + 1e-12
    up = np.array([0.0, 0.0, 1.0])
    forward = np.cross(left, up)
    forward /= np.linalg.norm(forward) + 1e-12
    rotation = np.column_stack((forward, left, up))
    return Rotation.from_matrix(rotation).as_quat(scalar_first=True)


def lower_body_ik_seed(
    model: mujoco.MjModel,
    constants: SimpleNamespace,
    target_joints: np.ndarray,
    q_init: np.ndarray,
    direction_weight: float = 0.0,
) -> np.ndarray:
    target_names = ("Pelvis", "L_Hip", "R_Hip", "L_Knee", "R_Knee", "L_Foot", "R_Foot")
    target_indices = [SMPLX_JOINTS.index(name) for name in target_names]
    body_ids = np.array([
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, constants.JOINTS_MAPPING[name])
        for name in target_names
    ])
    if np.any(body_ids < 0):
        raise ValueError("Could not resolve all lower-body IK target bodies")
    joint_names = [
        f"{side}_{name}_joint"
        for side in ("left", "right")
        for name in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
    ]
    joint_ids = np.array([
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in joint_names
    ])
    if np.any(joint_ids < 0):
        raise ValueError("Could not resolve all lower-body IK joints")
    addresses = model.jnt_qposadr[joint_ids]
    lower = model.jnt_range[joint_ids, 0]
    upper = model.jnt_range[joint_ids, 1]
    targets = target_joints[target_indices]
    direction_chains = tuple(
        (f"{side}_{start}", f"{side}_{end}")
        for side in ("L", "R")
        for start, end in (("Hip", "Knee"), ("Knee", "Ankle"), ("Ankle", "Foot"))
    )
    direction_body_names = {
        "L_Ankle": "left_ankle_pitch_link",
        "R_Ankle": "right_ankle_pitch_link",
    }

    def mapped_body_name(name: str) -> str:
        if name in constants.JOINTS_MAPPING:
            return constants.JOINTS_MAPPING[name]
        return direction_body_names[name]

    direction_body_ids = np.array([
        [
            mujoco.mj_name2id(
                model,
                mujoco.mjtObj.mjOBJ_BODY,
                mapped_body_name(name),
            )
            for name in chain
        ]
        for chain in direction_chains
    ])
    if np.any(direction_body_ids < 0):
        raise ValueError("Could not resolve all lower-body direction bodies")
    target_direction_points = np.array([
        [target_joints[SMPLX_JOINTS.index(name)] for name in chain]
        for chain in direction_chains
    ])
    target_directions = target_direction_points[:, 1] - target_direction_points[:, 0]
    target_directions /= np.linalg.norm(target_directions, axis=1, keepdims=True) + 1e-12
    data = mujoco.MjData(model)

    def direction_residual() -> np.ndarray:
        robot_directions = (
            data.xpos[direction_body_ids[:, 1]] - data.xpos[direction_body_ids[:, 0]]
        )
        robot_directions /= np.linalg.norm(robot_directions, axis=1, keepdims=True) + 1e-12
        return robot_directions - target_directions

    def solve(seed: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        q_candidate = q_init.copy()

        def residual(values: np.ndarray) -> np.ndarray:
            q_candidate[addresses] = values
            data.qpos[:] = q_candidate
            mujoco.mj_forward(model, data)
            position_residual = (data.xpos[body_ids] - targets).reshape(-1)
            if direction_weight <= 0.0:
                return position_residual
            return np.concatenate(
                (position_residual, direction_weight * direction_residual().reshape(-1))
            )

        result = least_squares(
            residual,
            np.clip(seed, lower + 1e-5, upper - 1e-5),
            bounds=(lower, upper),
            max_nfev=1000,
            ftol=1e-12,
            xtol=1e-12,
            gtol=1e-12,
        )
        q_candidate[addresses] = result.x
        data.qpos[:] = q_candidate
        mujoco.mj_forward(model, data)
        errors = np.linalg.norm(data.xpos[body_ids] - targets, axis=1)
        direction_delta = direction_residual()
        direction_errors = np.degrees(
            2.0 * np.arcsin(np.clip(np.linalg.norm(direction_delta, axis=1) / 2.0, 0.0, 1.0))
        )
        score = float(np.linalg.norm(residual(result.x)))
        return score, q_candidate.copy(), errors, direction_errors

    seeds = [q_init[addresses].copy()]
    for knee_degrees in (60.0, 90.0, 120.0, 140.0):
        for yaw_degrees in (0.0, 45.0, 90.0):
            seed = q_init[addresses].copy()
            seed[[3, 9]] = np.radians(knee_degrees)
            seed[2] = np.radians(-yaw_degrees)
            seed[8] = np.radians(yaw_degrees)
            seeds.append(seed)
    score, result, errors, direction_errors = min(
        (solve(seed) for seed in seeds), key=lambda item: item[0]
    )
    knee_degrees = np.degrees(result[addresses[[3, 9]]])
    print(
        "[TargetIKInit] lower-body errors mm="
        f"{np.round(errors * 1000.0, 1).tolist()} "
        f"directions deg={np.round(direction_errors, 1).tolist()} "
        f"direction_weight={direction_weight:g} "
        f"knees deg={np.round(knee_degrees, 1).tolist()} score={score:.4f}"
    )
    return result


def ground_points(joints: np.ndarray, grid_size: int = 5) -> np.ndarray:
    xy = joints[:, SMPLX_JOINTS.index("Pelvis"), :2]
    lower = xy.min(axis=0) - 0.75
    upper = xy.max(axis=0) + 0.75
    x_values = np.linspace(lower[0], upper[0], grid_size)
    y_values = np.linspace(lower[1], upper[1], grid_size)
    return np.array([[x, y, 0.0] for x in x_values for y in y_values])




def all_self_collision_pairs(xml_path: Path) -> list[tuple[str, str]]:
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    data.qpos[:] = model.qpos0
    mujoco.mj_forward(model, data)
    model.geom_margin[:] = np.maximum(model.geom_margin, 2e-3)
    mujoco.mj_collision(model, data)
    home_collision_pairs = set()
    for contact_id in range(data.ncon):
        contact = data.contact[contact_id]
        if contact.dist > 2e-3:
            continue
        body_a = int(model.geom_bodyid[int(contact.geom1)])
        body_b = int(model.geom_bodyid[int(contact.geom2)])
        home_collision_pairs.add(frozenset((body_a, body_b)))
    collision_bodies = []
    for body_id in range(1, model.nbody):
        has_collision_geom = any(
            model.geom_bodyid[geom_id] == body_id
            and not (
                model.geom_contype[geom_id] == 0
                and model.geom_conaffinity[geom_id] == 0
            )
            for geom_id in range(model.ngeom)
        )
        if has_collision_geom:
            collision_bodies.append(body_id)

    pairs = []
    for body_a, body_b in combinations(collision_bodies, 2):
        if frozenset((body_a, body_b)) in home_collision_pairs:
            continue
        weld_a = int(model.body_weldid[body_a])
        weld_b = int(model.body_weldid[body_b])
        if weld_a == weld_b:
            continue
        parent_weld_a = int(model.body_weldid[int(model.body_parentid[weld_a])])
        parent_weld_b = int(model.body_weldid[int(model.body_parentid[weld_b])])
        if parent_weld_a == weld_b or parent_weld_b == weld_a:
            continue
        name_a = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_a)
        name_b = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_b)
        if name_a is not None and name_b is not None:
            pairs.append((name_a, name_b))
    return pairs


def task_constants(urdf_path: Path) -> SimpleNamespace:
    return SimpleNamespace(
        ROBOT_DOF=29,
        ROBOT_HEIGHT=1.32,
        ROBOT_URDF_FILE=str(urdf_path),
        OBJECT_NAME="ground",
        DEMO_JOINTS=SMPLX_JOINTS,
        JOINTS_MAPPING={
            "Pelvis": "pelvis_contour_link",
            "L_Hip": "left_hip_pitch_link",
            "R_Hip": "right_hip_pitch_link",
            "L_Knee": "left_knee_link",
            "R_Knee": "right_knee_link",
            "L_Shoulder": "left_shoulder_roll_link",
            "R_Shoulder": "right_shoulder_roll_link",
            "L_Elbow": "left_elbow_link",
            "R_Elbow": "right_elbow_link",
            "L_Ankle": "left_ankle_intermediate_1_link",
            "R_Ankle": "right_ankle_intermediate_1_link",
            "L_Foot": "left_ankle_roll_sphere_5_link",
            "R_Foot": "right_ankle_roll_sphere_5_link",
            "L_Wrist": "left_rubber_hand_link",
            "R_Wrist": "right_rubber_hand_link",
        },
        FOOT_STICKING_LINKS=["left_ankle_roll_link", "right_ankle_roll_link"],
        MANUAL_LB={
            "3": -1.0, "4": -1.0, "5": -1.0, "6": -1.0,
            "20": -0.3, "21": -0.1, "26": -0.1, "27": -0.1, "28": -0.05,
            "33": -0.1, "34": -0.1, "35": -0.05,
        },
        MANUAL_UB={
            "3": 1.0, "4": 1.0, "5": 1.0, "6": 1.0,
            "20": 0.3, "25": 1.4, "26": 0.2, "27": 0.3, "28": 0.05,
            "32": 1.4, "33": 0.2, "34": 0.3, "35": 0.05,
        },
        MANUAL_COST={"19": 0.2, "20": 0.2},
        NOMINAL_TRACKING_INDICES=np.arange(19),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True, help="MOTIF SMPL-X clip (.npz)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--holosoma-retargeting", type=Path, default=paths.HOLOSOMA_RETARGETING,
                        help="the holosoma_retargeting package folder of the patched checkout")
    parser.add_argument("--urdf", type=Path, help="defaults to models/g1/g1_29dof.urdf in the checkout")
    parser.add_argument("--start-frame", type=int, default=0, help="first source frame")
    parser.add_argument("--max-frames", type=int, default=0, help="output frames at 30 Hz; 0 means all")
    parser.add_argument("--initial-iterations", type=int, default=30, help="SQP budget at frame zero")
    parser.add_argument("--iterations-per-frame", type=int, default=5, help="SQP budget at later frames")
    parser.add_argument("--checkpoint-interval", type=int, default=100,
                        help="write <output>.partial.npz every this many frames; 0 disables")
    parser.add_argument("--self-collision", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--self-collision-slack-weight", type=float, default=1e5,
                        help="quadratic penalty on self-collision slack; a negative value makes the constraints hard")
    parser.add_argument("--target-ik-init", action=argparse.BooleanOptionalAction, default=True,
                        help="seed frame zero with the leg IK fit")
    parser.add_argument("--target-ik-direction-weight", type=float, default=0.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    package_root = args.holosoma_retargeting.resolve()
    # The retargeter imports both `holosoma_retargeting.*` and its own `src` folder.
    sys.path[:0] = [str(package_root), str(package_root.parent)]
    from holosoma_retargeting.config_types.retargeter import SelfCollisionConfig
    from holosoma_retargeting.src.interaction_mesh_retargeter import InteractionMeshRetargeter
    from holosoma_retargeting.src.utils import extract_foot_sticking_sequence_velocity, preprocess_motion_data

    urdf = (args.urdf or package_root / "models/g1/g1_29dof.urdf").resolve()
    slack_weight = args.self_collision_slack_weight if args.self_collision_slack_weight >= 0 else None

    with np.load(args.input, allow_pickle=True) as source:
        metadata = {"fps": 30.0}
        if "metadata" in source.files:
            metadata.update(json.loads(str(np.asarray(source["metadata"]).item())))
        source_joints = np.asarray(source["joints"], dtype=np.float64)
    source_fps = float(metadata["fps"])
    stride = max(1, int(round(source_fps / 30.0)))
    stop = None if args.max_frames <= 0 else args.start_frame + args.max_frames * stride
    joints = source_joints[args.start_frame:stop:stride]
    if joints.shape[1:] != (55, 3):
        raise ValueError(f"Expected joints shape (T,55,3), got {joints.shape}")
    # Stored joints are +X right, +Y forward, +Z up; the robot world is +X forward, +Y left.
    joints = joints[..., [1, 0, 2]]
    joints[..., 1] *= -1.0

    constants = task_constants(urdf)
    self_collision_pairs = all_self_collision_pairs(urdf.with_suffix(".xml")) if args.self_collision else []
    if args.self_collision:
        print(f"[SelfCollision] Selected {len(self_collision_pairs)} body pairs")
    retargeter = InteractionMeshRetargeter(
        task_constants=constants,
        object_urdf_path=None,
        q_a_init_idx=-7,
        activate_foot_sticking=True,
        activate_obj_non_penetration=True,
        activate_joint_limits=True,
        self_collision=SelfCollisionConfig(
            enable=args.self_collision, pairs=self_collision_pairs, tolerance=SELF_COLLISION_TOLERANCE,
        ),
        self_collision_slack_weight=slack_weight,
        visualize=False,
        debug=False,
        initial_iterations=args.initial_iterations,
        iterations_per_frame=args.iterations_per_frame,
        checkpoint_interval=args.checkpoint_interval,
    )

    human_scale = constants.ROBOT_HEIGHT / SMPLX_HEIGHT
    joints = preprocess_motion_data(joints, retargeter, ["L_Foot", "R_Foot"], scale=human_scale, mat_height=0.0)

    q_init = np.asarray(retargeter.robot_model.qpos0[: retargeter.robot_nq], dtype=np.float64).copy()
    q_init[:3] = joints[0, SMPLX_JOINTS.index("Pelvis")]
    q_init[3:7] = initial_base_quaternion(joints)
    if args.target_ik_init:
        q_init = lower_body_ik_seed(
            retargeter.robot_model, constants, joints[0], q_init,
            direction_weight=args.target_ik_direction_weight,
        )

    foot_sticking = extract_foot_sticking_sequence_velocity(
        joints, SMPLX_JOINTS, ["L_Foot", "R_Foot"], velocity_threshold=0.01,
    )
    floor_points = ground_points(joints)
    object_poses = np.zeros((len(joints), 7), dtype=np.float64)
    object_poses[:, 3] = 1.0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    retargeted, _, _, _ = retargeter.retarget_motion(
        human_joint_motions=joints,
        object_poses=object_poses,
        object_poses_augmented=object_poses,
        object_points_local_demo=floor_points,
        object_points_local=floor_points,
        foot_sticking_sequences=foot_sticking,
        q_a_init=q_init[retargeter.q_a_indices],
        original=True,
        dest_res_path=str(args.output),
    )

    with np.load(args.output) as saved:
        result = {key: saved[key] for key in saved.files}
    result.update(
        qpos=retargeted,
        input_path=np.array(str(args.input.resolve())),
        robot_urdf=np.array(str(urdf)),
        retargeting_method=np.array("InteractionMesh"),
        source_fps=np.array(source_fps),
        source_start_frame=np.array(args.start_frame),
        source_stride=np.array(stride),
        human_scale=np.array(human_scale),
        self_collision_enable=np.array(args.self_collision),
        self_collision_body_pairs=np.array(self_collision_pairs),
        self_collision_tolerance=np.array(SELF_COLLISION_TOLERANCE),
        self_collision_slack_weight=np.array(slack_weight if slack_weight is not None else 0.0),
        target_ik_init=np.array(args.target_ik_init),
        target_ik_direction_weight=np.array(args.target_ik_direction_weight),
        mapped_joint_names=np.array(list(constants.JOINTS_MAPPING)),
        mapped_body_names=np.array(list(constants.JOINTS_MAPPING.values())),
    )
    np.savez_compressed(args.output, **result)
    partial = Path(f"{args.output}.partial.npz")
    if partial.exists():
        partial.unlink()
    print(f"Saved {len(retargeted)} frames to {args.output}")


if __name__ == "__main__":
    main()
