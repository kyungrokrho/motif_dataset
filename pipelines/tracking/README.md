# Motion tracker training

Two trackers were trained on MOTIF retargets for the 29-DoF Unitree G1. Both
track the body joints. Finger joints of the 60-value retargets are dropped
when the motions are exported.

| Folder | Tracker | Use in MOTIF |
| --- | --- | --- |
| [`supermimic/`](supermimic/README.md) | [supermimic_vibed](https://github.com/zita-ch/supermimic_vibed), an unofficial SuperMimic implementation on Isaac Lab | One policy per retargeting method over all 7,620 clips. These are the simulated tracking results of the paper. |
| [`unitree_rl_mjlab/`](unitree_rl_mjlab/README.md) | [unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab), BeyondMimic-style tracking on mjlab | One policy over a small bundle of clips. |

Each folder has a setup script that clones the tracker at the revision we
used and applies a patch, the script that converts retargets to the tracker's
motion format, and the training command.
