# unitree_rl_mjlab

This folder trains the BeyondMimic-style G1 tracking task of
[unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab) on
several MOTIF clips with one policy.

## Setup

```sh
cd pipelines/tracking/unitree_rl_mjlab
./setup.sh
```

`setup.sh` clones unitree_rl_mjlab into `third_party/unitree_rl_mjlab` at
revision `1425b15` and applies `unitree_rl_mjlab.patch`. Set
`UNITREE_RL_MJLAB_ROOT` to use another location. Install the checkout as its
README describes.

The stock task reads one motion and treats the whole file as one clip. The
patch adds bundles of clips to the motion command.

| Change | Effect |
| --- | --- |
| `clip_starts`, `clip_lengths`, `clip_names` in the motion file | A file without them is still one clip. |
| `uniform` and `start` sampling | An episode starts in a randomly chosen clip, at a random frame or at its first frame. |
| Resampling at clip ends | An episode never runs from one clip into the next. |
| `adaptive` sampling | Raises an error for bundles. Use `uniform`. |
| Imports of `MotionCommandCfg` | The task and the train and play scripts use the motion command of the checkout, where the changes above live. |

## Build a motion bundle

`build_motion_bundle.py` resamples each retargeted clip from 30 Hz to 50 Hz,
computes joint velocities and body states with MuJoCo on the G1 model of the
checkout, and concatenates the clips. It needs NumPy, SciPy, and MuJoCo.

```sh
python build_motion_bundle.py \
  --xml third_party/unitree_rl_mjlab/src/assets/robots/unitree_g1/xmls/g1.xml \
  --output ../../../outputs/tracking/bundle.npz \
  ../../../data/MOTIF/retarget/ours/00561.npz ../../../data/MOTIF/retarget/ours/02826.npz \
  ../../../data/MOTIF/retarget/ours/02868.npz ../../../data/MOTIF/retarget/ours/03643.npz
```

## Train and play

Run these from the checkout.

```sh
cd third_party/unitree_rl_mjlab
python scripts/train.py Unitree-G1-Tracking-No-State-Estimation \
  --motion-file ../../../../../outputs/tracking/bundle.npz \
  --env.commands.motion.sampling-mode uniform \
  --env.scene.num-envs 4096 --agent.max-iterations 30000

python scripts/play.py Unitree-G1-Tracking-No-State-Estimation \
  --motion-file ../../../../../outputs/tracking/bundle.npz \
  --checkpoint-file logs/rsl_rl/g1_tracking/<run>/model_<iteration>.pt
```

Our run used 4,096 environments and 30,000 iterations. Checkpoints are
written to `logs/rsl_rl/g1_tracking/<run>/`.

Our run tracked four clips (00561, 02826, 02868, 03643) with one policy. Its
references were T-pose continuation retargets made with an earlier
two-second lead-in. This run is separate from the tracking results reported
in the paper.
