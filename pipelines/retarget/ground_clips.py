#!/usr/bin/env python3
"""Lift retargeted G1 clips so that no sole sphere goes below the floor.

Each clip gets one constant root height offset: the depth of its lowest sole
point over the whole clip, measured with the eight foot collision spheres of
the G1 model on the plane z = 0. Clips that never go below the floor are
copied unchanged. Joint angles and horizontal motion are not modified.

  python ground_clips.py out/work/ours_body out/ours_grounded
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

import paths


def initialize_worker(model_path: str) -> None:
    global model, data, sole_ids, radii, root_z
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)
    ankles = [model.body(f"{side}_ankle_roll_link").id for side in ("left", "right")]
    sole_ids = np.flatnonzero(
        np.isin(model.geom_bodyid, ankles)
        & (model.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE)
        & ((model.geom_contype != 0) | (model.geom_conaffinity != 0))
    )
    if len(sole_ids) != 8:
        raise ValueError(f"Expected eight sole collision spheres, found {len(sole_ids)}")
    radii = model.geom_size[sole_ids, 0]
    free_joints = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
    if len(free_joints) != 1:
        raise ValueError("Expected one floating-base joint")
    root_z = int(model.jnt_qposadr[free_joints[0]]) + 2


def lowest_sole_z(poses: np.ndarray) -> np.ndarray:
    heights = np.empty(len(poses), dtype=np.float64)
    for frame, pose in enumerate(poses):
        data.qpos[:] = pose
        mujoco.mj_kinematics(model, data)
        heights[frame] = (data.geom_xpos[sole_ids, 2] - radii).min()
    return heights


def ground_clip(job: tuple[Path, Path]) -> dict:
    """Ground one clip. Call initialize_worker() first in this process."""
    source, destination = job
    with np.load(source, allow_pickle=False) as archive:
        original = archive["qpos"]
        if original.ndim != 2 or original.shape[1] != model.nq or not len(original):
            raise ValueError(f"{source.name}: unexpected qpos shape {original.shape}")
        if not np.isfinite(original).all():
            raise ValueError(f"{source.name}: non-finite qpos values")

        sole_z = lowest_sole_z(original)
        frame = int(sole_z.argmin())
        minimum = float(sole_z[frame])
        lift = 0.0 if minimum >= 0.0 else -minimum + 1e-9
        temporary = destination.with_name(destination.stem + ".tmp.npz")
        if lift:
            poses = original.copy()
            poses[:, root_z] += lift
            minimum_after = float(lowest_sole_z(poses[frame:frame + 1])[0])
            if not 0.0 <= minimum_after <= 1e-8:
                raise ValueError(f"{source.name}: shifted sole height {minimum_after:g} m")
            payload = dict(archive)
            payload["qpos"] = poses
            np.savez_compressed(temporary, **payload)
        else:
            minimum_after = minimum
            shutil.copyfile(source, temporary)
    temporary.replace(destination)
    return {
        "motion_id": source.stem,
        "frames": len(original),
        "lowest_frame": frame,
        "min_sole_z_before_m": minimum,
        "root_z_offset_m": lift,
        "min_sole_z_after_m": minimum_after,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="folder of 36-value body motions named <motion id>.npz")
    parser.add_argument("output", type=Path, help="a new folder for the grounded motions and diagnostics")
    parser.add_argument("--model-xml", type=Path, default=paths.GMR_G1_XML)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    source = args.source.resolve()
    destination = args.output.resolve()
    clips = sorted(path for path in source.glob("*.npz") if re.fullmatch(r"\d{5}\.npz", path.name))
    if not clips:
        parser.error(f"No numbered NPZ files in {source}")
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    destination.mkdir(parents=True, exist_ok=False)
    motions = destination / "motions"
    motions.mkdir()

    jobs = [(path, motions / path.name) for path in clips]
    rows = []
    print(f"Grounding {len(jobs)} clips with {args.workers} workers", flush=True)
    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=initialize_worker, initargs=(str(args.model_xml),),
    ) as pool:
        for row in pool.map(ground_clip, jobs, chunksize=4):
            rows.append(row)
            if len(rows) % 500 == 0:
                print(f"{len(rows)}/{len(jobs)} clips", flush=True)

    with (destination / "grounding_offsets.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lifts = np.asarray([row["root_z_offset_m"] for row in rows])
    summary = {
        "source": str(source),
        "output": str(motions),
        "ground_z_m": 0.0,
        "geometry": "Eight G1 MJCF foot collision spheres",
        "clips": len(rows),
        "frames": sum(row["frames"] for row in rows),
        "lifted_clips": int(np.count_nonzero(lifts)),
        "unchanged_clips": int(np.count_nonzero(lifts == 0)),
        "median_offset_m": float(np.median(lifts)),
        "p95_offset_m": float(np.percentile(lifts, 95)),
        "largest_offset_clip": rows[int(np.argmax(lifts))],
        "min_sole_z_after_m": min(row["min_sole_z_after_m"] for row in rows),
        "remaining_negative_minimum_clips": sum(row["min_sole_z_after_m"] < 0.0 for row in rows),
    }
    (destination / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
