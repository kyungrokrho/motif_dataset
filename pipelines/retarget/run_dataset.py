#!/usr/bin/env python3
"""Retarget a folder of MOTIF SMPL-X clips with one of the three released methods.

  gmr           GMR body, then Dex Retargeting fingers (60 qpos values)
  omniretarget  interaction-mesh body, then Dex Retargeting fingers (60 qpos values)
  ours          T-pose continuation with GMR and a posture cost, then a
                clip-level floor offset (36 qpos values)

Results go to <output-dir>/<method>/<motion id>.npz and intermediate body
motions to <output-dir>/work/. Finished clips are skipped, so an interrupted
run can be restarted. Split the work across processes with --shard-index and
--num-shards.

  python run_dataset.py --method gmr --smplx-dir data/MOTIF/smplx --output-dir outputs/retarget --ids 00001
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

import paths


HERE = Path(__file__).resolve().parent
METHODS = ("gmr", "omniretarget", "ours")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--smplx-dir", type=Path, required=True,
                        help="folder of <motion id>.npz clips; use the repaired clips for ours")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--ids", nargs="*", help="motion IDs; default is every clip in --smplx-dir")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--python", default=sys.executable, help="interpreter for the body solvers")
    parser.add_argument("--dex-python", default=sys.executable,
                        help="interpreter with dex_retargeting, if it lives in another environment")
    parser.add_argument("--smplx-models", type=Path, default=paths.SMPLX_MODELS)
    parser.add_argument("--device", default=None, help="device for the SMPL-X forward pass of ours")
    return parser.parse_args()


def valid(path: Path, frames: int, width: int) -> bool:
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=True) as archive:
            qpos = np.asarray(archive["qpos"])
        return qpos.shape == (frames, width) and bool(np.isfinite(qpos).all())
    except Exception:
        return False


def run(command: list[str], log: Path) -> bool:
    environment = os.environ.copy()
    # One solver thread per process: the clips are the unit of parallelism.
    environment.update(
        OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1", PYTHONUNBUFFERED="1", TQDM_DISABLE="1",
    )
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as handle:
        handle.write("COMMAND: " + " ".join(command) + "\n")
        handle.flush()
        completed = subprocess.run(
            command, cwd=HERE, env=environment, stdout=handle, stderr=subprocess.STDOUT, check=False,
        )
    return completed.returncode == 0


def dex(args, body: Path, g1_xml: Path, final: Path, log: Path) -> bool:
    final.parent.mkdir(parents=True, exist_ok=True)
    return run([
        args.dex_python, str(HERE / "dex_fingers.py"), "--body-motion", str(body),
        "--g1-xml", str(g1_xml), "--output", str(final),
    ], log)


def process_gmr(args, source: Path, frames: int) -> bool:
    motion_id = source.stem
    body = args.output_dir / "work/gmr_body" / f"{motion_id}.npz"
    final = args.output_dir / "gmr" / f"{motion_id}.npz"
    logs = args.output_dir / "work/logs/gmr"
    if valid(final, frames, 60):
        return True
    if not valid(body, frames, 36) and not run([
        args.python, str(HERE / "gmr_body.py"), "--input", str(source), "--output", str(body),
        "--smplx-models", str(args.smplx_models),
    ], logs / f"{motion_id}_body.log"):
        return False
    return dex(args, body, paths.GMR_G1_XML, final, logs / f"{motion_id}_dex.log") and valid(final, frames, 60)


def process_omniretarget(args, source: Path, frames: int) -> bool:
    motion_id = source.stem
    body = args.output_dir / "work/omniretarget_body" / f"{motion_id}.npz"
    final = args.output_dir / "omniretarget" / f"{motion_id}.npz"
    logs = args.output_dir / "work/logs/omniretarget"
    if valid(final, frames, 60):
        return True
    if not valid(body, frames, 36) and not run([
        args.python, str(HERE / "interaction_mesh_body.py"), "--input", str(source), "--output", str(body),
    ], logs / f"{motion_id}_body.log"):
        return False
    g1_xml = paths.HOLOSOMA_G1_URDF.with_suffix(".xml")
    return dex(args, body, g1_xml, final, logs / f"{motion_id}_dex.log") and valid(final, frames, 60)


def process_ours(args, source: Path, frames: int) -> bool:
    import ground_clips

    motion_id = source.stem
    body = args.output_dir / "work/ours_body" / f"{motion_id}.npz"
    final = args.output_dir / "ours" / f"{motion_id}.npz"
    if valid(final, frames, 36):
        return True
    command = [
        args.python, str(HERE / "tpose_continuation.py"), "--input", str(source), "--output", str(body),
        "--smplx-models", str(args.smplx_models),
    ]
    if args.device:
        command += ["--device", args.device]
    if not valid(body, frames, 36) and not run(command, args.output_dir / "work/logs/ours" / f"{motion_id}.log"):
        return False
    if not hasattr(ground_clips, "model"):
        ground_clips.initialize_worker(str(paths.GMR_G1_XML))
    final.parent.mkdir(parents=True, exist_ok=True)
    offsets = args.output_dir / "work/ours_grounding" / f"{motion_id}.json"
    offsets.parent.mkdir(parents=True, exist_ok=True)
    offsets.write_text(json.dumps(ground_clips.ground_clip((body, final)), indent=2) + "\n")
    return valid(final, frames, 36)


def main() -> None:
    args = parse_args()
    if not 0 <= args.shard_index < args.num_shards:
        raise SystemExit("--shard-index must be in [0, --num-shards)")
    args.output_dir = args.output_dir.resolve()
    args.smplx_models = args.smplx_models.resolve()
    if args.ids:
        sources = [args.smplx_dir.resolve() / f"{motion_id}.npz" for motion_id in args.ids]
    else:
        sources = sorted(args.smplx_dir.resolve().glob("*.npz"))
    sources = sources[args.shard_index::args.num_shards]
    processor = {"gmr": process_gmr, "omniretarget": process_omniretarget, "ours": process_ours}[args.method]
    status = args.output_dir / "work/status" / args.method / f"shard_{args.shard_index:02d}_of_{args.num_shards:02d}.json"
    status.parent.mkdir(parents=True, exist_ok=True)
    completed = failed = 0
    for index, source in enumerate(sources, start=1):
        try:
            with np.load(source, allow_pickle=True) as archive:
                frames = len(archive["transl"])
            success = processor(args, source, frames)
        except Exception as error:
            success = False
            print(f"{source.stem}: {type(error).__name__}: {error}", flush=True)
        completed += int(success)
        failed += int(not success)
        status.write_text(json.dumps({
            "method": args.method, "shard_index": args.shard_index, "num_shards": args.num_shards,
            "assigned": len(sources), "processed": index, "completed": completed, "failed": failed,
            "current": source.stem,
        }, indent=2) + "\n")
        print(
            f"[{args.method} {args.shard_index}/{args.num_shards}] "
            f"{index}/{len(sources)} {source.stem} {'OK' if success else 'FAILED'}",
            flush=True,
        )
    if failed:
        raise SystemExit(f"{failed} clip(s) failed; see {args.output_dir / 'work/logs' / args.method}")


if __name__ == "__main__":
    main()
