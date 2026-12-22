# SuperMimic

One SuperMimic policy is trained per retargeting method on all of its clips
and evaluated on every clip. The code is
[supermimic_vibed](https://github.com/zita-ch/supermimic_vibed) with a patch.

## MOTIF-trained G1 checkpoint

The [SuperMimic MOTIF 50k release](https://github.com/kyungrokrho/motif_dataset/releases/tag/supermimic-motif-50k)
provides the policy for the 29-DoF Unitree G1 after 50,000 training iterations.
Training used only the 7,620 MOTIF clips retargeted with T-pose continuation.
The checkpoint contains the policy weights and inference settings.

[Simulation playback](#play-a-reference-motion-in-simulation) ·
[Batch evaluation](#evaluate) · [VR teleoperation](#vr-teleoperation)

| BONES-SEED evaluation backend | Completed rollouts | Completion |
| --- | ---: | ---: |
| Isaac Lab (Newton/MuJoCo-Warp) | 4,910 / 5,000 | 98.20% |
| Native MuJoCo 3.15 | 4,853 / 5,000 | 97.06% |

Both evaluations used the same 5,000 entries (4,809 unique prop-free
references), flat ground, and 50 Hz control. Each rollout started at the
first reference frame without reset noise. Completion required reaching the
final frame within the pelvis height and tilt thresholds described below.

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

## Play a reference motion in simulation

After [setup](#setup), extract `motif_retarget.zip` into the repository's
`data/` directory. From `pipelines/tracking/supermimic/`, export a single
Unitree G1 reference and download the policy into the SuperMimic checkout.
This keeps both files visible inside the upstream Docker container.

```sh
supermimic_root="${SUPERMIMIC_ROOT:-third_party/supermimic_vibed}"
preview_dir="$supermimic_root/data/motif_preview"
mkdir -p "$preview_dir"

python export_motions.py --source ../../../data/MOTIF/retarget/ours \
  --ids 00021 --output "$preview_dir/references"

curl -fL https://github.com/kyungrokrho/motif_dataset/releases/download/supermimic-motif-50k/supermimic-motif-g1-50k.pt \
  -o "$preview_dir/supermimic-motif-g1-50k.pt"
```

Run the commands below from the SuperMimic checkout using its Isaac Lab Python
environment. With the upstream Docker setup, enter the running container with
`docker exec -it supermimic bash` and run them from `/workspace/supermimic`.

```sh
python supermimic/evaluate.py --run_dir data/motif_preview \
  --ckpt data/motif_preview/supermimic-motif-g1-50k.pt \
  --motion_dir data/motif_preview/references \
  --record data/motif_preview/rollout.npz

MUJOCO_GL=egl python tools/render.py \
  data/motif_preview/rollout.npz data/motif_preview/rollout.mp4 \
  --clips 00021 --seconds 10
```

The evaluator resamples the reference from 30 Hz to 50 Hz and runs the policy
in Isaac Lab with MuJoCo-Warp. The MP4 shows the simulated G1 as a solid robot
and the reference as a translucent overlay. Rendering requires FFmpeg. Use
the same clip ID in `--ids` and `--clips` to preview another motion.

## VR teleoperation

For a working VR simulation baseline, follow NVIDIA's GEAR-SONIC instructions
to set up a PICO headset and run the MuJoCo sim-to-sim loop with SONIC's own
checkpoint and pose streamer. [PICO setup](https://nvlabs.github.io/GR00T-WholeBodyControl/getting_started/vr_teleop_setup.html)
· [PICO whole-body teleoperation in simulation](https://nvlabs.github.io/GR00T-WholeBodyControl/tutorials/vr_wholebody_teleop.html#step-by-step-teleop-in-sim)

Using the MOTIF checkpoint with a live stream requires a SuperMimic adapter.
The adapter would retarget incoming poses to the 29-DoF G1 reference format,
build SuperMimic's observation history and reference goals, and run the
policy at 50 Hz. The released policy uses a future reference window of
approximately 0.9 seconds, so the adapter would also need buffering or
predicted reference poses. The MOTIF release supports prerecorded references
in simulation. Live VR and physical G1 deployment with these weights require
separate integration and validation.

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

After setup, evaluate the published checkpoint on a folder of exported
motion CSVs.

```sh
mkdir -p ../../../weights
curl -fL https://github.com/kyungrokrho/motif_dataset/releases/download/supermimic-motif-50k/supermimic-motif-g1-50k.pt \
  -o ../../../weights/supermimic-motif-g1-50k.pt

python evaluate_tracking.py \
  --ckpt ../../../weights/supermimic-motif-g1-50k.pt \
  --motion_dir ../../../outputs/tracking/gmr_csv \
  --output_dir ../../../outputs/tracking/motif_50k_eval --num_envs 64 --lazy_ref_bodies
```

For a checkpoint from a local training run, pass its path to `--ckpt` and
choose a separate `--output_dir`.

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

For the T-pose continuation experiment, export the solver output from
`tpose_continuation.py --temporal-smoothness-cost 0` directly to the tracker.
See the [T-pose continuation workflow](../../retarget/README.md#t-pose-continuation).
