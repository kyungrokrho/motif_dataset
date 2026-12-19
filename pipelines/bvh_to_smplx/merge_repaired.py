#!/usr/bin/env python3
"""Build a complete SMPL-X folder: repaired clips where they exist, originals elsewhere.

Step 4 of the rotation repair. Each --repaired folder holds the clips that
one repair_branches.py run changed. The output has one entry per clip of
--smplx-dir and a manifest.json that lists the repaired IDs. Entries are
symbolic links by default, so nothing is duplicated; --copy writes files.

  python merge_repaired.py --smplx-dir outputs/smplx \\
      --repaired outputs/repair/repaired_00001_01000 --repaired outputs/repair/repaired_01001_02000 \\
      --output outputs/smplx_repaired
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smplx-dir", type=Path, required=True, help="folder of the original clips")
    parser.add_argument("--repaired", type=Path, action="append", default=[],
                        help="folder of repaired clips; repeat for several batches")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--copy", action="store_true", help="copy files instead of linking them")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    corrected: dict[str, Path] = {}
    for directory in args.repaired:
        for path in sorted(directory.glob("*.npz")):
            if path.stem in corrected:
                raise RuntimeError(f"duplicate repaired motion {path.stem}")
            corrected[path.stem] = path.resolve()
    originals = sorted(args.smplx_dir.glob("*.npz"))
    unknown = set(corrected) - {path.stem for path in originals}
    if unknown:
        raise RuntimeError(f"repaired clips without an original: {sorted(unknown)[:10]}")
    args.output.mkdir(parents=True, exist_ok=True)
    for original in originals:
        target = corrected.get(original.stem, original.resolve())
        destination = args.output / original.name
        if destination.exists() or destination.is_symlink():
            if args.copy or destination.resolve() != target:
                raise RuntimeError(f"refusing to replace existing {destination}")
        elif args.copy:
            shutil.copyfile(target, destination)
        else:
            destination.symlink_to(target)
    manifest = {
        "motions": len(originals),
        "repaired_motions": len(corrected),
        "repaired_ids": sorted(corrected),
        "repaired_sources": [str(path) for path in args.repaired],
        "source": str(args.smplx_dir),
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({key: value for key, value in manifest.items() if key != "repaired_ids"}, indent=2))


if __name__ == "__main__":
    main()
