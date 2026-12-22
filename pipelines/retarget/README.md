# Robot retargeting

These scripts transfer MOTIF SMPL-X clips to the Unitree G1. The dataset
distributes the retargeted motion libraries in `data/MOTIF/retarget/`.

| Release folder | Body retargeting method | Finger retargeting | `qpos` values |
| --- | --- | --- | --- |
| `gmr` | [GMR](https://github.com/YanjieZe/GMR) with its default costs | [Dex Retargeting](https://github.com/dexsuite/dex-retargeting) to Inspire RH56 hands | 60 |
| `omniretarget` | Interaction mesh ([OmniRetarget](https://omniretarget.github.io/)) as implemented in [Holosoma](https://github.com/amazon-far/holosoma) | Dex Retargeting to Inspire RH56 hands | 60 |
| `ours` | [T-pose continuation](#t-pose-continuation) with GMR, a temporal posture cost, and clip-level floor alignment | — | 36 |

## Setup

The solvers are third-party projects. `setup_third_party.sh` clones them into
`third_party/` at the revisions used for the release and applies the patches
in `patches/`.

```sh
cd pipelines/retarget
./setup_third_party.sh
```

| Checkout | Revision | Patch |
| --- | --- | --- |
| `third_party/GMR` | `bb1bbe4` | `gmr.patch` adds a posture cost toward the previous solved pose, a sole-floor cost, and a stance-foot cost. It also passes zero expression coefficients to the SMPL-X model. All added costs default to zero. |
| `third_party/holosoma` | `470fd78` | `holosoma.patch` changes the interaction-mesh retargeter: separate SQP budgets for frame zero and later frames, contact-based self-collision constraints with a penalized slack, solver fallbacks, and periodic partial saves. |
| `third_party/inspire_rh56_hand_description` | `39bfca0` | none. Dex Retargeting reads its reference hand URDFs. |

Set `MOTIF_THIRD_PARTY` to use another location, or `GMR_ROOT`,
`HOLOSOMA_RETARGETING_ROOT`, and `INSPIRE_DESCRIPTION_ROOT` for existing
checkouts.

Run the scripts in a Python environment that has the solver dependencies.
They are separate from the base `uv` environment of this repository. Install
GMR and `holosoma_retargeting` as their READMEs describe, and install
`dex_retargeting` 0.4.6 for the fingers. We checked the scripts with
MuJoCo 3.11, mink, smplx, PyTorch 2.11 and CVXPY 1.8 for the body solvers, and
with `dex_retargeting` 0.4.6 in a second environment. `run_dataset.py` takes
`--dex-python` for that case.

Place the neutral SMPL-X model at `models/smplx/SMPLX_NEUTRAL.npz` as in the
[environment setup](../../README.md#environment-setup), or pass
`--smplx-models` with the folder that contains `smplx/`.

## Retarget a dataset

`run_dataset.py` runs one method over a folder of SMPL-X clips. Results go to
`<output-dir>/<method>/<motion id>.npz`. Intermediate body motions and logs go
to `<output-dir>/work/`.

```sh
python run_dataset.py --method gmr          --smplx-dir ../../data/MOTIF/smplx --output-dir ../../outputs/retarget
python run_dataset.py --method omniretarget --smplx-dir ../../data/MOTIF/smplx --output-dir ../../outputs/retarget
python run_dataset.py --method ours         --smplx-dir ../../outputs/smplx_repaired --output-dir ../../outputs/retarget
```

Use `--ids 00001 00002` to select clips. Finished clips are skipped when the
command is run again. Each process uses one solver thread, so split a large
run with `--num-shards N --shard-index i` and start one process per shard.
The interaction-mesh solver is the slowest of the three and took a few
minutes per 100 frames on one CPU core.

To generate the `outputs/smplx_repaired` input used in the T-pose
continuation example, follow the [rotation repair workflow](../bvh_to_smplx/README.md#rotation-repair).

## Methods step by step

### `gmr`

```sh
python gmr_body.py --input ../../data/MOTIF/smplx/00001.npz --output out/gmr_body/00001.npz
python dex_fingers.py --body-motion out/gmr_body/00001.npz --output out/gmr/00001.npz
```

`gmr_body.py` solves the clip frame by frame with GMR's differential IK for
the 29-DoF G1 (`g1_mocap_29dof.xml`). The first target is solved five extra
times before the recorded frame-zero solve. The result is not adjusted to the
floor.

`dex_fingers.py` fits, per hand and per frame, the five wrist-to-fingertip
vectors of the SMPL-X hand with Dex Retargeting's vector optimizer (scale
1.15, low-pass 0.2). SMPL-X has no fingertip joints, so each last phalanx is
extended by its own length. Six actuated joints and six coupled joints per hand
are written. Body and wrist joints are copied unchanged.
`assets/g1_inspire_rh56_kinematic.xml` defines the 60-value joint order.

### `omniretarget`

```sh
python interaction_mesh_body.py --input ../../data/MOTIF/smplx/00001.npz --output out/im_body/00001.npz
python dex_fingers.py --body-motion out/im_body/00001.npz --output out/omniretarget/00001.npz \
    --g1-xml third_party/holosoma/src/holosoma_retargeting/holosoma_retargeting/models/g1/g1_29dof.xml
```

`interaction_mesh_body.py` runs Holosoma's interaction-mesh retargeter on a
flat floor. The defaults are the release settings: an SQP budget of 30
iterations at frame zero and 5 at later frames, self-collision constraints
with slack weight 1e5, and a leg IK seed for frame zero.

### T-pose continuation

Use `--method ours` to select this method in `run_dataset.py`.

```sh
python tpose_continuation.py --input ../../outputs/smplx_repaired/00001.npz --output out/ours_body/00001.npz
python ground_clips.py out/ours_body out/ours
```

`tpose_continuation.py` prepends ten frames that move from the T-pose to the
first captured pose (`prepend_tpose.py`), solves the extended clip with GMR and
a posture cost of 3 toward the previous solved pose, and drops the ten lead-in
frames. For clips with sole geometry below the floor, `ground_clips.py`
applies a constant vertical root offset to place the lowest sole point at
floor level. The grounded clips are in `out/ours/motions/`.

The paper's ablations use the same script with other options.

| Variant | Options |
| --- | --- |
| T-pose continuation without the posture cost | `--temporal-smoothness-cost 0` |
| With a sole-floor cost | `--foot-floor-cost 1000 --floor-from <result solved without it>` |
| With floor and stance-foot costs | `--foot-floor-cost 1000 --foot-sticking-cost 20 --floor-from <result solved without them>` |

## Output files

Every result is an NPZ with `qpos` at 30 Hz and `fps`. `human_joints` holds
the 55 SMPL-X joints that were the solver's targets, in the robot world
(+X forward, +Y left, +Z up). The remaining keys record the solver settings.

| `qpos` values | Content |
| --- | --- |
| 0-2 | root position in metres |
| 3-6 | root quaternion (w, x, y, z) |
| 7-35 (36-value clips) | 29 body joints in Unitree order |
| 7-28, 41-47 (60-value clips) | the same 29 body joints: legs, waist and left arm, then right arm |
| 29-40, 48-59 (60-value clips) | 12 left and 12 right Inspire finger joints |

## Licenses

GMR is MIT licensed and Holosoma is Apache-2.0 licensed. The patches are
derived from those projects and keep their licenses.

The Inspire RH56 hand description declares Apache-2.0 in its `package.xml`.
Its reference URDFs come from the Inspire hand model of
[dex-urdf](https://github.com/dexsuite/dex-urdf), which lists that model as
CC BY-NC-SA 4.0. `assets/g1_inspire_rh56_kinematic.xml` contains the joint
tree of the Unitree G1 (BSD-3-Clause) with the joints of these hands and no
meshes.
