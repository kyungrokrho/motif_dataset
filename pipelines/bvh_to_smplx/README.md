# BVH to SMPL-X

These scripts convert MOTIF BVH clips to SMPL-X parameters and repair abrupt
jumps between rotation branches. They run in the base environment from the
[environment setup](../../README.md#environment-setup) and need the neutral
SMPL-X model at `models/smplx/SMPLX_NEUTRAL.npz`. Pass `--smplx-models` with
the folder that contains `smplx/` if the model is elsewhere.

## Conversion

```sh
uv run python pipelines/bvh_to_smplx/convert.py \
  --bvh-dir data/MOTIF/bvh --output-dir outputs/smplx 00001 00002

uv run python pipelines/bvh_to_smplx/convert.py \
  --bvh-dir data/MOTIF/bvh --output-dir outputs/smplx --all
```

`convert.py` maps joint rotations directly. For each of the 52 mapped SMPL-X
joints (pelvis, 21 body joints, and 15 joints per hand) it takes the global
rotation of the matching BVH joint, expresses it relative to the SMPL-X
parent, and changes the axes from BVH (+X right, +Y forward, +Z up) to SMPL-X
(+X left, +Y up, +Z forward). The root translation is the BVH hip position
minus the rest pelvis offset of the SMPL-X model. Jaw and eyes stay at
identity, and shape is neutral with `betas` at zero.

The 60 Hz capture is reduced to 30 Hz by keeping every second frame. There is
no optimization, smoothing, interpolation, scale fitting, or floor and contact
correction. `bvh.py` is the BVH reader the script uses.

Each output `<motion id>.npz` holds the SMPL-X parameters (`global_orient`,
`body_pose`, `jaw_pose`, `leye_pose`, `reye_pose`, `left_hand_pose`,
`right_hand_pose`, `transl`, `betas`), the 55 model `joints` in metres in BVH
axes, and a JSON `metadata` string.

## Rotation repair

A captured joint can jump between two rotation branches within one frame. The
repair finds such jumps, decides which side is unusual by comparing both with
the same joint in other clips, and rotates the unusual segment onto the usual
branch. It runs in four steps.

```sh
cd pipelines/bvh_to_smplx

# 1. Flag adjacent-frame steps of at least 90 degrees.
uv run python scan_jumps.py --smplx-dir ../../outputs/smplx \
  --start 1 --end 1000 --output ../../outputs/repair/scan_00001_01000

# 2. Score both sides of every flagged step against the other clips of the batch.
uv run python score_branches.py --smplx-dir ../../outputs/smplx \
  --events ../../outputs/repair/scan_00001_01000/events.csv \
  --start 1 --end 1000 --output ../../outputs/repair/score_00001_01000

# 3. Rotate unsupported segments onto the supported branch.
uv run python repair_branches.py --smplx-dir ../../outputs/smplx \
  --events ../../outputs/repair/score_00001_01000/events.csv \
  --output ../../outputs/repair/00001_01000/repaired_smplx

# 4. Build the full folder: repaired clips where they exist, originals elsewhere.
uv run python merge_repaired.py --smplx-dir ../../outputs/smplx \
  --repaired ../../outputs/repair/00001_01000/repaired_smplx \
  --output ../../outputs/smplx_repaired
```

For a full-dataset run, repeat steps 1 to 3 on the body joints in batches of
up to 1,000 clips (00001–01000, 01001–02000, …, 07001–07620). Each batch
provides its own rotation samples for scoring. In step 4, repeat `--repaired`
once per batch output directory.

| Step | Rule |
| --- | --- |
| Flag | A joint track is flagged when one frame-to-frame step is at least 90 degrees. Distances are sign-invariant quaternion angles. |
| Segments | A flagged track is split at steps of at least 60 degrees. Up to 30 frames on either side of a flagged step are summarized by their rotation medoid. |
| Support | The prior for a joint is its rotation sampled every tenth frame in the other clips of the batch. Support is the fraction of prior samples within 20 degrees of a medoid. |
| Vote | One side is the more typical one when its support is at least twice the other's and higher by at least 0.5 percentage points. Only clips with at least one step that favors the later side are processed. |
| Repair | An unsupported segment is rotated by one constant offset that takes its medoid to the medoid of the nearest trusted segment, which needs at least 2% support. Motion inside the segment is preserved. |
| Blend | Segment boundaries are blended with SLERP over up to five frames. |

A segment without a trusted neighbor is left unchanged. `repair_branches.py`
writes only the clips it changes, records every edit in their `metadata` and
in `repair_summary.json`, recomputes `joints` for the edited frames, and does
not overwrite existing output. `--joints hands` in steps 2 and 3 applies the
same procedure to the finger joints of clips with finger capture.

The repair relies on other clips of the batch, so a rare but valid pose can
have low support, and a consistently wrong orientation without a jump is not
detected.
