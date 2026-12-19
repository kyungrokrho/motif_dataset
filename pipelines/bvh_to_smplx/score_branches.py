#!/usr/bin/env python3
"""Score both sides of every flagged rotation step against a cross-motion prior.

Step 2 of the rotation repair. For each event from scan_jumps.py the joint
track is split at steps of at least 60 degrees, and the up-to-30 frames on
either side of the event are summarized by their rotation medoids. The prior
for a joint is its rotation sampled every tenth frame in the other clips
between --start and --end. Support is the fraction of prior samples within
20 degrees of a medoid. A side is the more typical one when its support is
at least twice the other's and higher by at least 0.5 percentage points.

The release scored the clips in batches of at most 1,000 (--start 1 --end
1000, --start 1001 --end 2000, ...), so each prior holds one batch.

With --joints hands the prior and the events use only clips with finger capture.

  python score_branches.py --smplx-dir outputs/smplx --events outputs/repair/scan/events.csv \\
      --start 1 --end 1000 --output outputs/repair/score_00001_01000
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from repair_branches import JOINT_SETS, has_fingers, load_pose


SAMPLE_STRIDE = 10
K_NEIGHBORS = 100
MEANINGFUL_MARGIN_DEG = 5.0
STRONG_MARGIN_DEG = 15.0
SUPPORT_RADIUS_DEG = 20.0


def quaternion_distance(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    dot = np.abs(np.sum(first * second, axis=-1))
    return np.degrees(2.0 * np.arccos(np.clip(dot, 0.0, 1.0)))


def medoid(quaternions: np.ndarray) -> np.ndarray:
    if len(quaternions) == 1:
        return quaternions[0]
    distance = quaternion_distance(quaternions[:, None], quaternions[None, :])
    return quaternions[int(np.argmin(distance.sum(axis=1)))]


def prior_radius(query: np.ndarray, references: np.ndarray, motion_ids: np.ndarray, exclude: int) -> float:
    allowed = motion_ids != exclude
    angle = quaternion_distance(references[allowed], query)
    k = min(K_NEIGHBORS, len(angle)) - 1
    return float(np.partition(angle, k)[k])


def prior_support(query: np.ndarray, references: np.ndarray, motion_ids: np.ndarray, exclude: int) -> float:
    allowed = motion_ids != exclude
    angle = quaternion_distance(references[allowed], query)
    return float(np.mean(angle <= SUPPORT_RADIUS_DEG))


def stable_segments(pose: np.ndarray, joint: int, frame: int) -> tuple[np.ndarray, np.ndarray, int, int]:
    rotations = Rotation.from_rotvec(pose[:, joint]).as_quat()
    step = quaternion_distance(rotations[1:], rotations[:-1])
    boundaries = np.flatnonzero(step >= 60.0) + 1
    previous = boundaries[boundaries < frame]
    following = boundaries[boundaries > frame]
    pre_start = int(previous[-1]) if len(previous) else 0
    post_end = int(following[0]) if len(following) else len(pose)
    # Use frames nearest the boundary while preventing a long segment from
    # dominating its representative state.
    pre = rotations[max(pre_start, frame - 30):frame]
    post = rotations[frame:min(post_end, frame + 30)]
    return medoid(pre), medoid(post), frame - pre_start, post_end - frame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smplx-dir", type=Path, required=True, help="folder of <motion id>.npz clips")
    parser.add_argument("--events", type=Path, required=True, help="events.csv written by scan_jumps.py")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=int, default=1, help="first motion number of the batch")
    parser.add_argument("--end", type=int, default=1000, help="last motion number of the batch, inclusive")
    parser.add_argument("--joints", choices=tuple(JOINT_SETS), default="body")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = [
        args.smplx_dir / f"{number:05d}.npz"
        for number in range(args.start, args.end + 1)
        if (args.smplx_dir / f"{number:05d}.npz").is_file()
    ]
    names, pose_keys = JOINT_SETS[args.joints]
    count = len(names)
    sampled: list[list[np.ndarray]] = [[] for _ in names]
    sampled_motion: list[list[np.ndarray]] = [[] for _ in names]
    skipped_no_finger = 0
    poses: dict[str, np.ndarray] = {}
    motion_number: dict[str, int] = {}
    for number, path in enumerate(paths):
        with np.load(path, allow_pickle=False) as archive:
            if args.joints == "hands" and not has_fingers(archive):
                skipped_no_finger += 1
                continue
            pose = load_pose(archive, pose_keys)
        poses[path.stem] = pose
        motion_number[path.stem] = number
        quaternion = Rotation.from_rotvec(pose[::SAMPLE_STRIDE].reshape(-1, 3)).as_quat()
        quaternion = quaternion.reshape(-1, count, 4)
        for joint in range(count):
            sampled[joint].append(quaternion[:, joint])
            sampled_motion[joint].append(np.full(len(quaternion), number, dtype=np.int16))
    references = [np.concatenate(values) for values in sampled]
    reference_motion = [np.concatenate(values) for values in sampled_motion]

    with args.events.open() as handle:
        events = [
            row for row in csv.DictReader(handle)
            if row["joint"] in names and row["motion_id"] in poses
        ]
    rows = []
    for event in events:
        motion_id = event["motion_id"]
        joint = names.index(event["joint"])
        frame = int(event["frame0"])
        before, after, pre_length, post_length = stable_segments(poses[motion_id], joint, frame)
        before_radius = prior_radius(
            before, references[joint], reference_motion[joint], motion_number[motion_id]
        )
        after_radius = prior_radius(
            after, references[joint], reference_motion[joint], motion_number[motion_id]
        )
        before_support = prior_support(
            before, references[joint], reference_motion[joint], motion_number[motion_id]
        )
        after_support = prior_support(
            after, references[joint], reference_motion[joint], motion_number[motion_id]
        )
        improvement = before_radius - after_radius
        support_difference = after_support - before_support
        support_ratio = (after_support + 1e-6) / (before_support + 1e-6)
        # Use probability mass around a state as the primary criterion. This
        # rejects small but dense systematic-error clusters that a kNN radius
        # alone can mistakenly treat as normal.
        if support_difference >= 0.01 and support_ratio >= 4.0:
            classification = "after_much_more_typical"
        elif support_difference >= 0.005 and support_ratio >= 2.0:
            classification = "after_more_typical"
        elif support_difference <= -0.01 and support_ratio <= 0.25:
            classification = "before_much_more_typical"
        elif support_difference <= -0.005 and support_ratio <= 0.5:
            classification = "before_more_typical"
        else:
            classification = "ambiguous_similar"
        rows.append({
            "motion_id": motion_id,
            "joint": event["joint"],
            "frame0": frame,
            "step_deg": float(event["step_deg"]),
            "pre_segment_frames": pre_length,
            "post_segment_frames": post_length,
            "before_prior_radius_deg": before_radius,
            "after_prior_radius_deg": after_radius,
            "after_typicality_improvement_deg": improvement,
            "before_prior_support_fraction": before_support,
            "after_prior_support_fraction": after_support,
            "after_to_before_support_ratio": support_ratio,
            "after_support_difference": support_difference,
            "classification": classification,
        })
    rows.sort(key=lambda row: row["after_support_difference"], reverse=True)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "events.csv").open("w", newline="") as handle:
        fieldnames = list(rows[0]) if rows else (
            "motion_id", "joint", "frame0", "step_deg", "pre_segment_frames",
            "post_segment_frames", "before_prior_radius_deg", "after_prior_radius_deg",
            "after_typicality_improvement_deg", "before_prior_support_fraction",
            "after_prior_support_fraction", "after_to_before_support_ratio",
            "after_support_difference", "classification",
        )
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    classes = (
        "after_much_more_typical", "after_more_typical", "ambiguous_similar",
        "before_more_typical", "before_much_more_typical",
    )
    counts = {name: sum(row["classification"] == name for row in rows) for name in classes}
    motion_counts = {
        name: len({row["motion_id"] for row in rows if row["classification"] == name})
        for name in classes
    }
    after_rows = [row for row in rows if row["classification"].startswith("after_")]
    summary = {
        "scope": f"SMPL-X {'+'.join(pose_keys)} joints only; adjacent geodesic step >=90 degrees",
        "joints": args.joints,
        "motions_skipped_no_finger": skipped_no_finger,
        "motions_scanned": len(poses),
        "events": len(rows),
        "affected_motions": len({row["motion_id"] for row in rows}),
        "prior": {
            "same_joint_samples_from_other_motions_in_range": [args.start, args.end],
            "sample_stride": SAMPLE_STRIDE,
            "knn": K_NEIGHBORS,
            "score": "100-neighbor quaternion-geodesic radius; lower is more typical",
            "primary_score": "fraction of cross-motion samples within 20 degrees; higher is more typical",
            "support_radius_deg": SUPPORT_RADIUS_DEG,
            "meaningful_margin_deg": MEANINGFUL_MARGIN_DEG,
            "strong_margin_deg": STRONG_MARGIN_DEG,
        },
        "event_counts": counts,
        "motion_counts_nonexclusive": motion_counts,
        "after_more_typical_total_events": len(after_rows),
        "after_more_typical_affected_motions": len({row["motion_id"] for row in after_rows}),
        "top_after_more_typical": after_rows[:25],
        "warning": (
            "This is a cross-motion pose-prior candidate count, not ground-truth error labels. "
            "Rare valid actions can also have low prior density."
        ),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
