#!/usr/bin/env python3
"""Find one-frame SMPL-X local-joint rotations above a geodesic threshold.

Step 1 of the rotation repair. Every adjacent-frame step of at least 90
degrees in a body or finger joint becomes one row of <output>/events.csv.
These are candidates: fast real motion can also exceed the threshold, so
score_branches.py decides which side of each step is unusual.

  python scan_jumps.py --smplx-dir outputs/smplx --output outputs/repair/scan
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

BODY = (
    "LeftUpLeg", "RightUpLeg", "Spine", "LeftLeg", "RightLeg", "Spine1",
    "LeftFoot", "RightFoot", "Spine3", "LeftToeBase", "RightToeBase", "Neck1",
    "LeftShoulder", "RightShoulder", "Head", "LeftArm", "RightArm",
    "LeftForeArm", "RightForeArm", "LeftHand", "RightHand",
)
# MANO/SMPL-X hand-pose parameter order.
FINGERS = (
    "Index1", "Index2", "Index3", "Middle1", "Middle2", "Middle3",
    "Pinky1", "Pinky2", "Pinky3", "Ring1", "Ring2", "Ring3",
    "Thumb1", "Thumb2", "Thumb3",
)


def events_for(array, names, mid, threshold):
    rotations = array.reshape(len(array), len(names), 3)
    q = Rotation.from_rotvec(rotations.reshape(-1, 3)).as_quat().reshape(len(array), len(names), 4)
    dot = np.abs(np.sum(q[1:] * q[:-1], axis=-1))
    angle = np.degrees(2 * np.arccos(np.clip(dot, 0, 1)))
    frames, joints = np.nonzero(angle >= threshold)
    return [{"motion_id": mid, "frame0": int(frame + 1), "joint": names[joint],
             "step_deg": float(angle[frame, joint])} for frame, joint in zip(frames, joints)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smplx-dir", type=Path, required=True, help="folder of <motion id>.npz clips")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=int, default=1, help="first motion number")
    parser.add_argument("--end", type=int, default=7620, help="last motion number, inclusive")
    parser.add_argument("--threshold", type=float, default=90.0, help="degrees")
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    events, motions, total_frames = [], [], 0
    for number in range(args.start, args.end + 1):
        path = args.smplx_dir / f"{number:05d}.npz"
        if not path.exists():
            continue
        motions.append(path.stem)
        with np.load(path, allow_pickle=False) as data:
            total_frames += len(data["body_pose"])
            events += events_for(data["body_pose"], BODY, path.stem, args.threshold)
            events += events_for(data["left_hand_pose"], tuple("Left" + n for n in FINGERS), path.stem, args.threshold)
            events += events_for(data["right_hand_pose"], tuple("Right" + n for n in FINGERS), path.stem, args.threshold)
    events.sort(key=lambda row: (row["motion_id"], row["frame0"], -row["step_deg"], row["joint"]))
    with (output / "events.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=("motion_id", "frame0", "joint", "step_deg"))
        writer.writeheader()
        writer.writerows(events)
    affected = sorted({row["motion_id"] for row in events})
    top_by_motion = []
    for mid in affected:
        group = [row for row in events if row["motion_id"] == mid]
        peak = max(group, key=lambda row: row["step_deg"])
        top_by_motion.append({"motion_id": mid, "event_count": len(group),
                              "peak_frame0": peak["frame0"], "peak_joint": peak["joint"],
                              "peak_step_deg": peak["step_deg"]})
    with (output / "motions.csv").open("w", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=("motion_id", "event_count", "peak_frame0", "peak_joint", "peak_step_deg"),
        )
        writer.writeheader()
        writer.writerows(top_by_motion)
    summary = {"range_inclusive": [args.start, args.end], "motions_scanned": len(motions),
               "frames_scanned": total_frames, "threshold_deg": args.threshold,
               "events": len(events), "affected_motions": len(affected), "motion_ids": affected}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
