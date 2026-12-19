#!/usr/bin/env python3
"""Repair unsupported SMPL-X rotation segments by moving them onto a supported branch.

Step 3 of the rotation repair. A joint track is split wherever one frame
steps by at least 60 degrees. score_branches.py has scored both sides of
every flagged step against rotations of the same joint in other clips.
Segments on the less supported side of a step are rotated by one constant
offset that takes their medoid to the medoid of the nearest trusted segment,
which keeps the motion inside the segment. Segment boundaries are blended
with SLERP over up to five frames. A segment is used as a target only if at
least 2% of the prior lies within 20 degrees of it.

Only clips that change are written, to <output>/<motion id>.npz, and the
original clips are left untouched. merge_repaired.py builds the full folder.

  python repair_branches.py --smplx-dir outputs/smplx \\
      --events outputs/repair/score/events.csv --output outputs/repair/repaired_smplx
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


REPO = Path(__file__).resolve().parents[2]
BODY = (
    "LeftUpLeg", "RightUpLeg", "Spine", "LeftLeg", "RightLeg", "Spine1",
    "LeftFoot", "RightFoot", "Spine3", "LeftToeBase", "RightToeBase", "Neck1",
    "LeftShoulder", "RightShoulder", "Head", "LeftArm", "RightArm",
    "LeftForeArm", "RightForeArm", "LeftHand", "RightHand",
)
# MANO/SMPL-X hand-pose parameter order, left hand then right hand.
FINGERS = (
    "Index1", "Index2", "Index3", "Middle1", "Middle2", "Middle3",
    "Pinky1", "Pinky2", "Pinky3", "Ring1", "Ring2", "Ring3",
    "Thumb1", "Thumb2", "Thumb3",
)
HANDS = tuple("Left" + name for name in FINGERS) + tuple("Right" + name for name in FINGERS)
# joint set -> (joint names, SMPL-X pose keys concatenated in that order)
JOINT_SETS = {
    "body": (BODY, ("body_pose",)),
    "hands": (HANDS, ("left_hand_pose", "right_hand_pose")),
}


def load_pose(data, keys: tuple[str, ...]) -> np.ndarray:
    """Concatenate the named axis-angle pose arrays into (frames, joints, 3)."""
    parts = [np.asarray(data[key], dtype=np.float32).reshape(len(data[key]), -1, 3) for key in keys]
    return np.concatenate(parts, axis=1)


def store_pose(data: dict, keys: tuple[str, ...], pose: np.ndarray) -> None:
    """Split a (frames, joints, 3) pose back into the named arrays."""
    offset = 0
    for key in keys:
        width = np.asarray(data[key]).shape[1] // 3
        data[key] = pose[:, offset:offset + width].reshape(len(pose), -1).astype(np.float32)
        offset += width


def clip_metadata(data) -> dict:
    return json.loads(str(data["metadata"])) if "metadata" in data else {}


def has_fingers(data) -> bool:
    """False for clips without finger capture, whose hand poses carry no motion."""
    if "bvh_no_finger/" in clip_metadata(data).get("source_bvh", ""):
        return False
    return bool(np.any(data["left_hand_pose"]) or np.any(data["right_hand_pose"]))


C = np.array([[-1, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=np.float32)
BLEND_FRAMES = 5


def distance(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    dot = np.abs(np.sum(first * second, axis=-1))
    return np.degrees(2.0 * np.arccos(np.clip(dot, 0.0, 1.0)))


def medoid(quaternions: np.ndarray) -> np.ndarray:
    if len(quaternions) == 1:
        return quaternions[0]
    # Cap long segments for an inexpensive, uniformly spaced representative.
    if len(quaternions) > 100:
        quaternions = quaternions[np.linspace(0, len(quaternions) - 1, 100).astype(int)]
    pairwise = distance(quaternions[:, None], quaternions[None, :])
    return quaternions[int(np.argmin(pairwise.sum(axis=1)))]


def segments_for(quaternions: np.ndarray) -> tuple[list[tuple[int, int]], dict[int, int]]:
    step = distance(quaternions[1:], quaternions[:-1])
    boundaries = [0] + (np.flatnonzero(step >= 60.0) + 1).tolist() + [len(quaternions)]
    segments = [(boundaries[i], boundaries[i + 1]) for i in range(len(boundaries) - 1)]
    by_start = {start: index for index, (start, _) in enumerate(segments)}
    return segments, by_start


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smplx-dir", type=Path, required=True, help="folder of <motion id>.npz clips")
    parser.add_argument("--events", type=Path, required=True, help="events.csv written by score_branches.py")
    parser.add_argument("--output", type=Path, required=True, help="folder for the repaired clips")
    parser.add_argument("--smplx-models", type=Path, default=REPO / "models",
                        help="folder that contains smplx/SMPLX_NEUTRAL.npz")
    parser.add_argument("--device", default=None, help="such as cuda:0 or cpu; default is CUDA when available")
    parser.add_argument("--joints", choices=tuple(JOINT_SETS), default="body",
                        help="which SMPL-X joints to repair (events must come from the same set)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    names, pose_keys = JOINT_SETS[args.joints]
    with args.events.open() as handle:
        all_rows = [row for row in csv.DictReader(handle) if row["joint"] in names]
    after_motions = {
        row["motion_id"] for row in all_rows if row["classification"].startswith("after_")
    }
    rows = [
        row for row in all_rows
        if row["motion_id"] in after_motions and row["classification"] != "ambiguous_similar"
    ]
    by_motion_joint: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_motion_joint[(row["motion_id"], row["joint"])].append(row)
    args.output.mkdir(parents=True, exist_ok=True)
    pending = []
    reports = []
    for motion_id in sorted(after_motions):
        source_path = args.smplx_dir / f"{motion_id}.npz"
        with np.load(source_path, allow_pickle=False) as archive:
            data = {key: archive[key] for key in archive.files}
        original = load_pose(data, pose_keys)
        repaired = original.copy()
        edited: set[int] = set()
        motion_repairs = []
        for (mid, joint_name), joint_rows in by_motion_joint.items():
            if mid != motion_id:
                continue
            joint = names.index(joint_name)
            quaternion = Rotation.from_rotvec(original[:, joint]).as_quat()
            segments, by_start = segments_for(quaternion)
            votes = [dict(good=0, bad=0, support=[], anchors=[]) for _ in segments]
            for row in joint_rows:
                frame = int(row["frame0"])
                if frame not in by_start:
                    continue
                right = by_start[frame]
                left = right - 1
                before_support = float(row["before_prior_support_fraction"])
                after_support = float(row["after_prior_support_fraction"])
                votes[left]["support"].append(before_support)
                votes[right]["support"].append(after_support)
                if row["classification"].startswith("after_"):
                    votes[left]["bad"] += 1
                    votes[right]["good"] += 1
                    a, b = segments[right]
                    votes[right]["anchors"].append(medoid(quaternion[a:min(b, a + 30)]))
                else:
                    votes[left]["good"] += 1
                    votes[right]["bad"] += 1
                    a, b = segments[left]
                    votes[left]["anchors"].append(medoid(quaternion[max(a, b - 30):b]))
            support = np.asarray([
                float(np.mean(vote["support"])) if vote["support"] else np.nan
                for vote in votes
            ])
            good_indices = [
                index for index, vote in enumerate(votes)
                if vote["good"] > vote["bad"]
                and not np.isnan(support[index]) and support[index] >= 0.02
            ]
            bad_indices = [
                index for index, vote in enumerate(votes)
                if vote["bad"] > vote["good"]
                or (vote["good"] + vote["bad"] > 0
                    and not np.isnan(support[index]) and support[index] < 0.02)
            ]
            if not good_indices:
                continue
            for segment_index in bad_indices:
                start, end = segments[segment_index]
                # Prefer the nearest explicitly normal segment, then its
                # cross-motion support mass.
                target_index = max(
                    good_indices,
                    key=lambda candidate: (
                        -abs(candidate - segment_index),
                        -1.0 if np.isnan(support[candidate]) else support[candidate],
                    ),
                )
                target_start, target_end = segments[target_index]
                source_rep = medoid(quaternion[start:end])
                target_rep = medoid(np.asarray(votes[target_index]["anchors"]))
                delta = Rotation.from_quat(target_rep) * Rotation.from_quat(source_rep).inv()
                corrected = delta * Rotation.from_quat(quaternion[start:end])
                repaired[start:end, joint] = corrected.as_rotvec().astype(np.float32)
                edited.update(range(start, end))
                motion_repairs.append({
                    "joint": joint_name,
                    "source_segment": [start, end],
                    "target_segment": [target_start, target_end],
                    "source_support": None if np.isnan(support[segment_index]) else float(support[segment_index]),
                    "target_support": None if np.isnan(support[target_index]) else float(support[target_index]),
                    "branch_offset_deg": float(delta.magnitude() * 180.0 / np.pi),
                    "source_frames": end - start,
                })

            # ToeBase is a narrow-range leaf joint: its mesh can remain visibly
            # folded even when no single adjacent step exceeds 90 degrees.
            # Once a high-support normal branch is established, also remap
            # contiguous frames farther than 45 degrees from that branch.
            if "ToeBase" in joint_name and good_indices:
                best = max(good_indices, key=lambda index: support[index])
                target_start, target_end = segments[best]
                target_rep = medoid(np.asarray(votes[best]["anchors"]))
                current_q = Rotation.from_rotvec(repaired[:, joint]).as_quat()
                abnormal = distance(current_q, target_rep) > 45.0
                changes = np.diff(np.r_[False, abnormal, False].astype(np.int8))
                starts, ends = np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)
                already = {(item["source_segment"][0], item["source_segment"][1])
                           for item in motion_repairs if item["joint"] == joint_name}
                for start, end in zip(starts, ends):
                    if end - start < 2 or (int(start), int(end)) in already:
                        continue
                    run_q = Rotation.from_rotvec(repaired[start:end, joint]).as_quat()
                    source_rep = medoid(run_q)
                    delta = Rotation.from_quat(target_rep) * Rotation.from_quat(source_rep).inv()
                    repaired[start:end, joint] = (
                        delta * Rotation.from_quat(run_q)
                    ).as_rotvec().astype(np.float32)
                    edited.update(range(int(start), int(end)))
                    motion_repairs.append({
                        "joint": joint_name,
                        "source_segment": [int(start), int(end)],
                        "target_segment": [target_start, target_end],
                        "source_support": None,
                        "target_support": float(support[best]),
                        "branch_offset_deg": float(delta.magnitude() * 180.0 / np.pi),
                        "source_frames": int(end - start),
                        "toe_full_clip_extension": True,
                    })

        # Blend only inside edited regions at their boundaries. This preserves
        # neighboring trusted frames while removing residual branch seams.
        for repair in motion_repairs:
            joint = names.index(repair["joint"])
            start, end = repair["source_segment"]
            if start > 0 and end - start > 1:
                right = min(end - 1, start + BLEND_FRAMES)
                anchors = Rotation.from_rotvec(repaired[[start - 1, right], joint])
                times = np.arange(start - 1, right + 1, dtype=np.float64)
                repaired[start - 1:right + 1, joint] = Slerp([start - 1, right], anchors)(times).as_rotvec()
                edited.update(range(start, right + 1))
            if end < len(repaired) and end - start > 1:
                left = max(start, end - BLEND_FRAMES - 1)
                anchors = Rotation.from_rotvec(repaired[[left, end], joint])
                times = np.arange(left, end + 1, dtype=np.float64)
                repaired[left:end + 1, joint] = Slerp([left, end], anchors)(times).as_rotvec()
                edited.update(range(left, end))
        if not edited:
            continue
        store_pose(data, pose_keys, repaired)
        metadata = clip_metadata(data)
        metadata["prior_branch_repair"] = {
            "joints": args.joints,
            "source": str(source_path.resolve()),
            "repairs": motion_repairs,
            "method": "cross-motion support voting + constant SO(3) branch offset + boundary SLERP",
        }
        metadata["postprocessing"] = list(metadata.get("postprocessing", [])) + [
            "Cross-motion prior branch repair; source preserved"
        ]
        data["metadata"] = np.asarray(json.dumps(metadata, ensure_ascii=False))
        pending.append((motion_id, data, repaired, sorted(edited)))
        reports.append({
            "motion_id": motion_id,
            "edited_frames": len(edited),
            "repairs": motion_repairs,
        })

    import smplx
    import torch
    device = torch.device(args.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    model = smplx.create(
        str(args.smplx_models), model_type="smplx", gender="neutral", ext="npz",
        num_betas=10, use_pca=False, flat_hand_mean=True, batch_size=1,
    ).to(device).eval()
    for motion_id, data, _, edited in pending:
        for start in range(0, len(edited), 256):
            ids = np.asarray(edited[start:start + 256], dtype=np.int64)
            with torch.inference_mode():
                kwargs = {key: torch.as_tensor(data[key][ids], device=device) for key in
                          ("global_orient", "body_pose", "jaw_pose", "leye_pose", "reye_pose",
                           "left_hand_pose", "right_hand_pose", "transl")}
                kwargs["betas"] = torch.as_tensor(data["betas"], device=device).expand(len(ids), -1)
                kwargs["expression"] = torch.zeros((len(ids), 10), device=device)
                data["joints"][ids] = model(**kwargs, return_verts=False).joints[:, :55].cpu().numpy() @ C
        destination = args.output / f"{motion_id}.npz"
        if destination.exists():
            raise FileExistsError(f"refusing to overwrite {destination}")
        np.savez_compressed(destination, **data)
    summary = {
        "source_after_better_events": sum(
            row["classification"].startswith("after_") for row in all_rows
        ),
        "candidate_motions": len(after_motions),
        "motions_written": len(pending),
        "joints": args.joints,
        "reports": reports,
    }
    (args.output.parent / "repair_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps({key: value for key, value in summary.items() if key != "reports"}, indent=2))


if __name__ == "__main__":
    main()
