# SuperMimic

One SuperMimic policy is trained per retargeting method on all of its clips
and evaluated on every clip. The code is
[supermimic_vibed](https://github.com/zita-ch/supermimic_vibed) with a patch.

## Setup

```sh
cd pipelines/tracking/supermimic
./setup.sh
```

`setup.sh` clones supermimic_vibed into `third_party/supermimic_vibed` at
revision `2a26b2f` and applies `supermimic.patch`. Set `SUPERMIMIC_ROOT` to
use another location. Then install Isaac Lab and build the G1 model as the
supermimic_vibed README describes (`tools/setup.sh` and
`tools/download_data.sh`).

The patch makes these changes.

| Change | Reason |
| --- | --- |
| `--lazy_ref_bodies` in training and evaluation | Reference body states are computed on demand, so a library of 7,620 clips fits in GPU memory. |
| Reset bins end before the last frame of a clip | Clips of 50k+1 frames at 50 Hz had a reset bin that started on the final frame. |
| Termination reasons and per-term rewards in `train_log.csv` | Height and tilt terminations are logged separately. |
| `--wandb`, `--json_out`, `--motion_dir` for `tools/test_env.py` | Optional logging and paths. |

## Export the motions

`export_motions.py` writes one 30 Hz CSV per clip: root position, root
quaternion (x, y, z, w), and the 29 body joints. It needs only NumPy.

```sh
python export_motions.py --source ../../../data/MOTIF/retarget/gmr \
  --output ../../../outputs/tracking/gmr_csv
```

## Train

```sh
PYTHON=/path/to/isaaclab/python ./train.sh ../../../outputs/tracking/gmr_csv motif_gmr 0
```

The arguments are the motion folder, a run name, and the GPU index.
Checkpoints are written every 2,000 iterations to
`third_party/supermimic_vibed/logs/<run name>/`. Inside the Docker container
of supermimic_vibed, `python` is the right interpreter and `PYTHON` can be
omitted.

| Setting | Value |
| --- | --- |
| Environments | 2,048 |
| Iterations | 100,000, with the learning-rate decay over the same length |
| Replay buffer | 500 steps per environment |
| World-model and policy batch | 1,024 each |
| Seed | 0 |

All other settings are the defaults of supermimic_vibed.

## Evaluate

```sh
python evaluate_tracking.py \
  --ckpt third_party/supermimic_vibed/logs/motif_gmr/ckpt_050000.pt \
  --motion_dir ../../../outputs/tracking/gmr_csv \
  --output_dir ../../../outputs/tracking/gmr_eval --num_envs 64 --lazy_ref_bodies
```

Every clip is rolled out once from its first frame at 50 Hz on flat terrain
with the deterministic policy, without noise or domain randomization. A clip
is complete when the rollout reaches its final frame without the pelvis
differing from the reference by more than 0.25 m in height or 0.8 in the
rotation-matrix entry R_zz. `summary.json` reports this as `supermimic`,
together with the normalized return and tracking errors. `per_motion.csv` has
one row per clip. The same rollout also records a stricter rule in the style
of the mjlab G1 tracking task (`mjlab_default_g1`), which adds the torso and
a 0.25 m height limit on ankles and wrists. An interrupted evaluation resumes
when the command is run again.

## Runs in the paper

The paper reports the 50,000-iteration checkpoint of one run per method, each
evaluated on its own 7,620 training references.

| Motion library | Completion | Normalized return |
| --- | --- | --- |
| GMR | 90.73% | 0.694 |
| OmniRetarget | 98.40% | 0.899 |
| T-pose continuation | 94.69% | 0.804 |

The GMR and OmniRetarget libraries are the body joints of the released `gmr`
and `omniretarget` clips. The T-pose continuation library is the solver output
on repaired SMPL-X with the ten-frame lead-in and without the posture cost and
the floor offset of the released `ours` clips
(`tpose_continuation.py --temporal-smoothness-cost 0` in
[robot retargeting](../../retarget/README.md#ours)).
