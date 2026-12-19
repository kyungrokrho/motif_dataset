#!/usr/bin/env python3
"""Evaluate one SuperMimic checkpoint on every clip of a motion library.

Each clip is rolled out once from its first frame with the deterministic
policy, without noise or domain randomization. A clip completes when the
rollout reaches the final frame without the pelvis leaving the reference by
more than 0.25 m in height or 0.8 in the rotation-matrix entry R_zz
("supermimic" in the output). The same rollout also records a stricter rule
in the style of the mjlab G1 tracking task: the same two thresholds on the
torso, plus 0.25 m height error on either ankle or wrist ("mjlab_default_g1").

Results go to <output_dir>/per_motion.csv and <output_dir>/summary.json. An
interrupted evaluation resumes from per_motion_partial.json.

  python evaluate_tracking.py --ckpt <run>/ckpt_050000.pt --motion_dir <csv folder> \\
      --output_dir outputs/tracking/eval --num_envs 64 --lazy_ref_bodies
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("SUPERMIMIC_ROOT", os.path.join(HERE, "third_party", "supermimic_vibed"))
sys.path.insert(0, REPO)

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", required=True)
parser.add_argument("--motion_dir", required=True)
parser.add_argument("--output_dir", required=True)
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--max_clips", type=int, default=0)
parser.add_argument("--lazy_ref_bodies", action="store_true")
add_launcher_args(parser)
args = parser.parse_args()

summary_path = os.path.join(args.output_dir, "summary.json")
if os.path.isfile(summary_path):
    print(f"[skip] completed output already exists: {summary_path}", flush=True)
    raise SystemExit(0)

import numpy as np
import torch

import supermimic.networks as networks
from supermimic.env import TrackingSim, make_sim
from supermimic.kinematics import G1Kinematics
from supermimic.mdp import MAX_STEP_REWARD, MDP, OBS_DIM, unflatten_state
from supermimic.motion import ACTOR_GOAL_DIM, CONTROL_DT, MotionLib
from supermimic.networks import Policy
from supermimic.robot import TRACKED_BODIES, default_joint_pos_list
from supermimic.rotations import rot_angle_sq

device = args.device
os.makedirs(args.output_dir, exist_ok=True)
kin = G1Kinematics(device)
motion = MotionLib.from_dir(
    args.motion_dir, kin, device, precompute_bodies=not args.lazy_ref_bodies
)
mdp = MDP(kin, motion, torch.tensor(default_joint_pos_list(), device=device))
checkpoint = torch.load(args.ckpt, map_location=device)
history_length = checkpoint["args"]["hist"]
networks.AMP_DTYPE = (
    torch.bfloat16 if checkpoint["args"].get("amp", "none") == "bf16" else None
)
policy = Policy(OBS_DIM, ACTOR_GOAL_DIM, hist=history_length).to(device)
policy.load_state_dict(checkpoint["pi"])
policy.eval()

EE_NAMES = (
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
)
EE_INDEX = torch.tensor([TRACKED_BODIES.index(name) for name in EE_NAMES], device=device)
TORSO_INDEX = TRACKED_BODIES.index("torso_link")
EE_THRESHOLD_M = 0.25


@torch.no_grad()
def evaluate(environment: TrackingSim) -> list[dict]:
    total = len(motion.names) if args.max_clips <= 0 else min(args.max_clips, len(motion.names))
    partial_path = os.path.join(args.output_dir, "per_motion_partial.json")
    rows: list[dict] = []
    if os.path.isfile(partial_path):
        with open(partial_path) as handle:
            rows = json.load(handle)
        print(f"resuming from {len(rows)}/{total} completed clips", flush=True)
    completed_clips = {int(row["clip_index"]) for row in rows}
    # Longest clips first balances the dynamic worker queue.
    order = sorted(
        (clip for clip in range(total) if clip not in completed_clips),
        key=lambda clip: int(motion.clip_len[clip]),
        reverse=True,
    )
    if not order:
        return rows
    count = min(args.num_envs, len(order))
    slots_all = torch.arange(count, device=device)
    current_clip = torch.tensor(order[:count], dtype=torch.long, device=device)
    queue_index = count
    environment.reset(slots_all, motion.clip_start[current_clip])
    environment.done_eval[:] = False
    environment.failed_eval[:] = False
    state = environment.state()
    obs = mdp.obs(state, environment.a_prev, environment.xi)
    history = obs.unsqueeze(1).repeat(1, history_length, 1)
    active = torch.ones(count, dtype=torch.bool, device=device)

    steps = torch.zeros(count, dtype=torch.long, device=device)
    super_height = torch.zeros(count, dtype=torch.bool, device=device)
    super_tilt = torch.zeros(count, dtype=torch.bool, device=device)
    mj_anchor_height = torch.zeros(count, dtype=torch.bool, device=device)
    mj_anchor_tilt = torch.zeros(count, dtype=torch.bool, device=device)
    mj_ee = torch.zeros(count, dtype=torch.bool, device=device)
    mj_ee_peak = torch.zeros(count, device=device)
    mj_ee_worst = torch.zeros(count, dtype=torch.long, device=device)
    reward_sum = torch.zeros(count, device=device)
    root_pos_error_sum = torch.zeros(count, device=device)
    root_ori_error_sum = torch.zeros(count, device=device)
    body_pos_error_sum = torch.zeros(count, device=device)
    body_ori_error_sum = torch.zeros(count, device=device)
    completed = len(rows)
    dummy_clip = int(torch.argmax(motion.clip_len))
    started = time.time()

    def clear(slots: torch.Tensor) -> None:
        steps[slots] = 0
        super_height[slots] = False
        super_tilt[slots] = False
        mj_anchor_height[slots] = False
        mj_anchor_tilt[slots] = False
        mj_ee[slots] = False
        mj_ee_peak[slots] = 0
        mj_ee_worst[slots] = 0
        reward_sum[slots] = 0
        root_pos_error_sum[slots] = 0
        root_ori_error_sum[slots] = 0
        body_pos_error_sum[slots] = 0
        body_ori_error_sum[slots] = 0

    def finish(slot: int) -> None:
        nonlocal completed
        clip = int(current_clip[slot])
        root_failed = bool(super_height[slot] or super_tilt[slot])
        mj_failed = bool(mj_anchor_height[slot] or mj_anchor_tilt[slot] or mj_ee[slot])
        denom = max(int(steps[slot]), 1)
        rows.append(
            {
                "motion": motion.names[clip],
                "clip_index": clip,
                "duration_s": round((int(motion.clip_len[clip]) - 1) * CONTROL_DT, 4),
                "evaluated_s": round(int(steps[slot]) * CONTROL_DT, 4),
                "supermimic_success": not root_failed,
                "mjlab_success": not mj_failed,
                "height_failure": bool(super_height[slot]),
                "tilt_failure": bool(super_tilt[slot]),
                "mj_anchor_height_failure": bool(mj_anchor_height[slot]),
                "mj_anchor_tilt_failure": bool(mj_anchor_tilt[slot]),
                "ee_height_failure": bool(mj_ee[slot]),
                "ee_height_peak_m": float(mj_ee_peak[slot]),
                "ee_height_worst": EE_NAMES[int(mj_ee_worst[slot])],
                "normalized_return": float(reward_sum[slot] / (denom * MAX_STEP_REWARD)),
                "root_position_error_mean_cm": float(root_pos_error_sum[slot] / denom * 100.0),
                "root_orientation_error_mean_deg": float(
                    torch.rad2deg(root_ori_error_sum[slot] / denom)
                ),
                "tracked_body_position_error_mean_cm": float(
                    body_pos_error_sum[slot] / denom * 100.0
                ),
                "tracked_body_orientation_error_mean_deg": float(
                    torch.rad2deg(body_ori_error_sum[slot] / denom)
                ),
            }
        )
        completed += 1
        if completed % 100 == 0 or completed == total:
            elapsed = time.time() - started
            rate = completed / max(elapsed, 1e-6)
            eta = (total - completed) / max(rate, 1e-6)
            print(
                f"progress {completed}/{total} | {rate:.2f} clips/s | ETA {eta / 60:.1f} min",
                flush=True,
            )
            temporary_path = partial_path + ".tmp"
            with open(temporary_path, "w") as handle:
                json.dump(rows, handle)
            os.replace(temporary_path, partial_path)

    while completed < total:
        state = environment.state()
        obs = mdp.obs(state, environment.a_prev, environment.xi)
        history = torch.cat((history[:, 1:], obs.unsqueeze(1)), dim=1)
        action = policy(history, motion.goal(environment.f, state[0], state[1])[0])
        out = environment.step(action)
        steps[active] += 1
        reward_sum[active] += out["r"][active]

        slots = active.nonzero(as_tuple=False).flatten()
        frames = out["f"][slots] + 1
        # out["s1"] is the physical state before any reset; eval mode never auto-resets.
        next_state = unflatten_state(out["s1"])
        selected_state = tuple(value[slots] for value in next_state)
        robot_body_p, robot_body_R, _, _ = kin.forward(*selected_state)
        ref_body_p, ref_body_R, _, _ = motion.body_state(frames)
        root_pos_error_sum[slots] += torch.linalg.vector_norm(
            selected_state[0] - motion.root_p[frames], dim=-1
        )
        root_ori_error_sum[slots] += torch.sqrt(
            rot_angle_sq(selected_state[1], motion.root_R[frames])
        )
        body_pos_error_sum[slots] += torch.linalg.vector_norm(
            robot_body_p - ref_body_p, dim=-1
        ).mean(dim=-1)
        body_ori_error_sum[slots] += torch.sqrt(
            rot_angle_sq(robot_body_R, ref_body_R)
        ).mean(dim=-1)
        robot_body_z = robot_body_p[:, EE_INDEX, 2]
        ref_body_z = ref_body_p[:, EE_INDEX, 2]
        ee_error = (robot_body_z - ref_body_z).abs()
        peak, worst = ee_error.max(dim=-1)
        improved = peak > mj_ee_peak[slots]
        mj_ee_worst[slots] = torch.where(improved, worst, mj_ee_worst[slots])
        mj_ee_peak[slots] = torch.maximum(mj_ee_peak[slots], peak)
        mj_ee[slots] |= (ee_error > EE_THRESHOLD_M).any(dim=-1)
        mj_anchor_height[slots] |= (
            robot_body_p[:, TORSO_INDEX, 2] - ref_body_p[:, TORSO_INDEX, 2]
        ).abs() > 0.25
        mj_anchor_tilt[slots] |= (
            robot_body_R[:, TORSO_INDEX, 2, 2] - ref_body_R[:, TORSO_INDEX, 2, 2]
        ).abs() > 0.8
        super_height[slots] |= out["termination_terms"]["height"][slots]
        super_tilt[slots] |= out["termination_terms"]["tilt"][slots]

        ended = active & out["done"]
        ended_slots = ended.nonzero(as_tuple=False).flatten()
        if not len(ended_slots):
            continue
        for slot in ended_slots.tolist():
            finish(slot)

        available = len(order) - queue_index
        new_count = min(len(ended_slots), available)
        if new_count:
            reuse = ended_slots[:new_count]
            new_clips = torch.tensor(
                order[queue_index : queue_index + new_count], dtype=torch.long, device=device
            )
            queue_index += new_count
            current_clip[reuse] = new_clips
            clear(reuse)
            environment.reset(reuse, motion.clip_start[new_clips])
            environment.done_eval[reuse] = False
            environment.failed_eval[reuse] = False
            reset_state = environment.state()
            reset_obs = mdp.obs(reset_state, environment.a_prev, environment.xi)
            history[reuse] = reset_obs[reuse].unsqueeze(1).repeat(1, history_length, 1)
        retired = ended_slots[new_count:]
        if len(retired):
            active[retired] = False
            current_clip[retired] = dummy_clip
            environment.reset(retired, motion.clip_start[dummy_clip].expand(len(retired)))
            environment.done_eval[retired] = False
            reset_state = environment.state()
            reset_obs = mdp.obs(reset_state, environment.a_prev, environment.xi)
            history[retired] = reset_obs[retired].unsqueeze(1).repeat(1, history_length, 1)
    return rows


def save(rows: list[dict]) -> None:
    rows.sort(key=lambda row: int(row["clip_index"]))
    with open(os.path.join(args.output_dir, "per_motion.csv"), "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    n = len(rows)
    sm_ok = sum(row["supermimic_success"] for row in rows)
    mj_ok = sum(row["mjlab_success"] for row in rows)
    summary = {
        "checkpoint": os.path.abspath(args.ckpt),
        "checkpoint_iteration": int(checkpoint["iteration"]),
        "motion_dir": os.path.abspath(args.motion_dir),
        "motions_evaluated": n,
        "protocol": "deterministic frame-zero rollout, no noise/DR; single-frame hard thresholds",
        "supermimic": {
            "success": sm_ok,
            "failure": n - sm_ok,
            "success_rate": sm_ok / n,
            "height_threshold_m": 0.25,
            "tilt_component_threshold": 0.8,
        },
        "mjlab_default_g1": {
            "success": mj_ok,
            "failure": n - mj_ok,
            "success_rate": mj_ok / n,
            "anchor_height_threshold_m": 0.25,
            "anchor_tilt_component_threshold": 0.8,
            "ankle_wrist_height_threshold_m": EE_THRESHOLD_M,
        },
        "failure_reasons_nonexclusive": {
            "supermimic_pelvis_height": sum(row["height_failure"] for row in rows),
            "supermimic_pelvis_tilt": sum(row["tilt_failure"] for row in rows),
            "mjlab_torso_height": sum(row["mj_anchor_height_failure"] for row in rows),
            "mjlab_torso_tilt": sum(row["mj_anchor_tilt_failure"] for row in rows),
            "ee_height": sum(row["ee_height_failure"] for row in rows),
        },
        "tracking_quality": {
            key: {
                "mean": float(np.mean([row[key] for row in rows])),
                "median": float(np.median([row[key] for row in rows])),
                "p95": float(np.percentile([row[key] for row in rows], 95)),
            }
            for key in (
                "normalized_return",
                "root_position_error_mean_cm",
                "root_orientation_error_mean_deg",
                "tracked_body_position_error_mean_cm",
                "tracked_body_orientation_error_mean_deg",
            )
        },
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(os.path.join(args.output_dir, "summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
    partial_path = os.path.join(args.output_dir, "per_motion_partial.json")
    if os.path.isfile(partial_path):
        os.remove(partial_path)
    print(json.dumps(summary, indent=2), flush=True)


sim_cfg = make_sim(device, args)
with launch_simulation(sim_cfg, args):
    requested = len(motion.names) if args.max_clips <= 0 else min(args.max_clips, len(motion.names))
    partial_path = os.path.join(args.output_dir, "per_motion_partial.json")
    partial_count = len(json.load(open(partial_path))) if os.path.isfile(partial_path) else 0
    remaining = requested - partial_count
    if remaining <= 0:
        save(json.load(open(partial_path)))
        raise SystemExit(0)
    env = TrackingSim(sim_cfg, min(args.num_envs, remaining), motion, mdp, eval_mode=True)
    save(evaluate(env))
