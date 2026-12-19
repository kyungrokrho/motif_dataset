#!/usr/bin/env python3
"""Add Inspire RH56 finger channels to a 29-DoF G1 body motion.

Dex Retargeting's vector optimizer fits, per hand and per frame, the five
wrist-to-fingertip vectors of the SMPL-X hand expressed in a palm frame. The
six actuated joints of each hand and the six coupled joints that follow them
are written into a 60-value MuJoCo configuration. It follows the joint tree:
7 floating-base values, legs, waist and left arm (values 7-28), 12 left
finger joints (29-40), right arm (41-47), 12 right finger joints (48-59).
Wrists and body are copied unchanged.

  python dex_fingers.py --body-motion out/gmr_body/00001.npz --output out/gmr/00001.npz
"""
from __future__ import annotations

import argparse
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from tqdm import tqdm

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
FINGERS = ("Thumb", "Index", "Middle", "Ring", "Pinky")
TARGET_JOINT_NAMES = [
    "pinky_proximal_joint",
    "ring_proximal_joint",
    "middle_proximal_joint",
    "index_proximal_joint",
    "thumb_proximal_pitch_joint",
    "thumb_proximal_yaw_joint",
]
SCALING_FACTOR = 1.15
LOW_PASS_ALPHA = 0.2


def kinematic_hand_urdf(source: Path, destination: Path) -> None:
    """Keep only the joint tree, so no mesh file is needed."""
    tree = ET.parse(source)
    root = tree.getroot()
    for link in root.findall("link"):
        for tag in ("visual", "collision", "inertial"):
            for element in list(link.findall(tag)):
                link.remove(element)
    tree.write(destination, encoding="utf-8", xml_declaration=True)


def build_retargeter(side: str, urdf_dir: Path, workdir: Path):
    from dex_retargeting.retargeting_config import RetargetingConfig

    source = urdf_dir / f"inspire_hand_{side}_ref.urdf"
    urdf_path = workdir / f"inspire_hand_{side}_kinematic.urdf"
    kinematic_hand_urdf(source, urdf_path)
    config = RetargetingConfig(
        type="vector",
        urdf_path=str(urdf_path),
        target_joint_names=TARGET_JOINT_NAMES.copy(),
        target_origin_link_names=["base"] * 5,
        target_task_link_names=["thumb_tip", "index_tip", "middle_tip", "ring_tip", "pinky_tip"],
        target_link_human_indices=np.array([[0] * 5, [4, 8, 12, 16, 20]]),
        scaling_factor=SCALING_FACTOR,
        low_pass_alpha=LOW_PASS_ALPHA,
        ignore_mimic_joint=False,
    )
    return config.build()


def copy_body_motion(
    qpos_29: np.ndarray, model_29: mujoco.MjModel, model_inspire: mujoco.MjModel,
) -> np.ndarray:
    qpos = np.tile(model_inspire.qpos0, (len(qpos_29), 1)).astype(np.float64)
    qpos[:, :7] = qpos_29[:, :7]
    for joint_id in range(1, model_29.njnt):
        joint_name = mujoco.mj_id2name(model_29, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
        target_id = mujoco.mj_name2id(model_inspire, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if target_id < 0:
            continue
        source_address = int(model_29.jnt_qposadr[joint_id])
        target_address = int(model_inspire.jnt_qposadr[target_id])
        qpos[:, target_address] = qpos_29[:, source_address]
    return qpos


def normalized(vector: np.ndarray) -> np.ndarray:
    return vector / (np.linalg.norm(vector) + 1e-12)


def fingertip_vectors(human_joints: np.ndarray, side: str) -> np.ndarray:
    """Wrist-to-fingertip vectors in a palm frame (z along the palm, y across it)."""
    prefix = "L" if side == "left" else "R"
    wrist = human_joints[SMPLX_JOINTS.index(f"{prefix}_Wrist")]
    metacarpals = np.stack(
        [human_joints[SMPLX_JOINTS.index(f"{prefix}_{finger}1")] for finger in FINGERS[1:]]
    )
    palm_forward = normalized(metacarpals.mean(axis=0) - wrist)
    index_base = human_joints[SMPLX_JOINTS.index(f"{prefix}_Index1")]
    pinky_base = human_joints[SMPLX_JOINTS.index(f"{prefix}_Pinky1")]
    palm_across = pinky_base - index_base if side == "left" else index_base - pinky_base
    palm_across -= palm_forward * float(palm_across @ palm_forward)
    local_y = normalized(palm_across)
    local_z = palm_forward
    local_x = normalized(np.cross(local_y, local_z))
    local_y = normalized(np.cross(local_z, local_x))
    world_from_hand = np.column_stack((local_x, local_y, local_z))

    vectors = []
    for finger in FINGERS:
        joint_2 = human_joints[SMPLX_JOINTS.index(f"{prefix}_{finger}2")]
        joint_3 = human_joints[SMPLX_JOINTS.index(f"{prefix}_{finger}3")]
        # SMPL-X has no fingertip joint: extend the last phalanx by its own length.
        fingertip = joint_3 + (joint_3 - joint_2)
        vectors.append(world_from_hand.T @ (fingertip - wrist))
    return np.asarray(vectors, dtype=np.float64)


def apply_dex_fingers(
    qpos: np.ndarray, human_joints: np.ndarray, model_inspire: mujoco.MjModel,
    retargeters: dict[str, object],
) -> None:
    for retargeter in retargeters.values():
        retargeter.reset()
    for frame in tqdm(range(len(qpos)), desc="Dex Retargeting fingers"):
        for side, retargeter in retargeters.items():
            hand_qpos = retargeter.retarget(fingertip_vectors(human_joints[frame], side))
            for joint_name, value in zip(retargeter.joint_names, hand_qpos):
                integrated_name = f"{side}_inspire_{joint_name}"
                joint_id = mujoco.mj_name2id(model_inspire, mujoco.mjtObj.mjOBJ_JOINT, integrated_name)
                if joint_id < 0:
                    raise ValueError(f"Missing integrated joint: {integrated_name}")
                qpos_address = int(model_inspire.jnt_qposadr[joint_id])
                if model_inspire.jnt_limited[joint_id]:
                    value = np.clip(
                        value, model_inspire.jnt_range[joint_id, 0], model_inspire.jnt_range[joint_id, 1],
                    )
                qpos[frame, qpos_address] = value
        # Coupled joints follow their driver through the model's polynomial equalities.
        for equality_id in range(model_inspire.neq):
            if model_inspire.eq_type[equality_id] != mujoco.mjtEq.mjEQ_JOINT:
                continue
            dependent_joint = int(model_inspire.eq_obj1id[equality_id])
            driver_joint = int(model_inspire.eq_obj2id[equality_id])
            dependent_address = int(model_inspire.jnt_qposadr[dependent_joint])
            driver_address = int(model_inspire.jnt_qposadr[driver_joint])
            driver_value = qpos[frame, driver_address]
            coefficients = model_inspire.eq_data[equality_id, :5]
            qpos[frame, dependent_address] = sum(
                coefficients[power] * driver_value**power for power in range(5)
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--body-motion", type=Path, required=True,
                        help="output of gmr_body.py, interaction_mesh_body.py or tpose_continuation.py")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--g1-xml", type=Path, default=paths.GMR_G1_XML,
                        help="29-DoF model the body motion was solved for")
    parser.add_argument("--inspire-xml", type=Path, default=paths.INSPIRE_XML)
    parser.add_argument("--hand-urdf-dir", type=Path, default=paths.INSPIRE_HAND_URDFS)
    parser.add_argument("--max-frames", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with np.load(args.body_motion, allow_pickle=True) as source:
        result = {key: source[key] for key in source.files}
    qpos_29 = np.asarray(result["qpos"], dtype=np.float64)
    human_joints = np.asarray(result["human_joints"], dtype=np.float64)
    if args.max_frames > 0:
        qpos_29 = qpos_29[: args.max_frames]
        human_joints = human_joints[: args.max_frames]
    if len(qpos_29) != len(human_joints):
        raise ValueError("Body motion and human joints have different frame counts")

    model_29 = mujoco.MjModel.from_xml_path(str(args.g1_xml))
    model_inspire = mujoco.MjModel.from_xml_path(str(args.inspire_xml))
    if qpos_29.shape[1] == model_inspire.nq:
        qpos = qpos_29.copy()
    else:
        qpos = copy_body_motion(qpos_29, model_29, model_inspire)
    with tempfile.TemporaryDirectory(prefix="dex-inspire-") as temp_dir:
        workdir = Path(temp_dir)
        retargeters = {
            side: build_retargeter(side, args.hand_urdf_dir, workdir) for side in ("left", "right")
        }
        apply_dex_fingers(qpos, human_joints, model_inspire, retargeters)

    from importlib.metadata import version

    result.update(
        qpos=qpos,
        human_joints=human_joints,
        robot_xml=np.array(str(args.inspire_xml.resolve())),
        body_motion_path=np.array(str(args.body_motion.resolve())),
        finger_retargeting_method=np.array("dex-retargeting-vector"),
        finger_retargeting_version=np.array(version("dex_retargeting")),
        finger_pipeline_version=np.array(2),
        finger_scaling_factor=np.array(SCALING_FACTOR),
        finger_low_pass_alpha=np.array(LOW_PASS_ALPHA),
        finger_tip_extrapolation=np.array(1.0),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **result)
    print(f"Saved {len(qpos)} frames to {args.output}")


if __name__ == "__main__":
    main()
