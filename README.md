# MOTIF

[📄 Paper](https://arxiv.org/abs/2612.28923) ·
[🌐 Project website](https://motifdataset.github.io/) ·
[📦 Dataset downloads](https://motifdataset.github.io/snu-aril-motif-download/)

<picture><img src="assets/motif_teaser.gif" alt="Unitree G1 robots performing MOTIF motions"></picture>

MOTIF is an optical motion capture dataset for humanoid robotics. It combines
whole-body motion and detailed finger articulation with English captions and
motions retargeted to the Unitree G1. Its 7,620 clips span locomotion, dance,
object and scene interactions, acting, and everyday activities. Each of the
25,992 annotated segments has three English captions in short, detailed, and
plain versions.

This repository accompanies **MOTIF: A Language-Annotated Motion Capture Dataset
with Integrated Fingers**.

## TODO

- [x] ~~Release the paper on arXiv~~
- [x] ~~Release the original motions (about 65 hours) in BVH and SMPL-X with finger articulation~~
- [x] ~~Release English captions~~
- [x] ~~Release motions retargeted to the Unitree G1~~
- [x] ~~Release code for SMPL-X conversion, retargeting, captioning, text-to-motion, and tracking~~
- [ ] Release left-right mirrored motions, bringing the total to about 130 hours
- [ ] Release object data for object-interaction motions
- [ ] Release scene data for scene-interaction motions

## Environment setup

Install Python 3.10 or newer and [uv](https://docs.astral.sh/uv/). Clone the
repository and install the base environment for inspecting the dataset and
running the interactive viewer.

```sh
git clone https://github.com/kyungrokrho/motif_dataset.git
cd motif_dataset
uv sync --locked
```

Install optional dependencies for the workflows you use.

| Workflow | Setup |
| --- | --- |
| Caption generation | `uv sync --locked --extra captioning` |
| Text-to-motion training and generation | `uv sync --locked --extra t2m` |
| Offline video rendering | `uv sync --locked --extra render` |

For the viewer, caption rendering, or video rendering, download the neutral
model from [SMPL-X](https://smpl-x.is.tue.mpg.de/) and place the file at
`models/smplx/SMPLX_NEUTRAL.npz`. Offline rendering uses OpenGL (EGL on
headless Linux), and video export requires FFmpeg on your `PATH`.

## Dataset files

Get the ZIP bundles you need from the [MOTIF download page](https://motifdataset.github.io/snu-aril-motif-download/).
Extract them into the same parent directory. Each ZIP contains a `MOTIF/`
directory, so extracting into `data/` produces this layout:

| ZIP bundle | Path after extraction |
| --- | --- |
| `motif_metadata.zip` | `data/MOTIF/motions.parquet` |
| `motif_captions.zip` | `data/MOTIF/captions/` |
| `motif_bvh.zip` | `data/MOTIF/bvh/` |
| `motif_smplx.zip` | `data/MOTIF/smplx/` |
| `motif_retarget.zip` | `data/MOTIF/retarget/` |

Pass `data/MOTIF` as the dataset root if you use this layout. With the metadata,
captions, and SMPL-X bundles extracted, inspect a captioned motion.

```sh
uv run motif-inspect --data-root data/MOTIF --split test --motion-id 00021
```

## Research workflows

1. [BVH to SMPL-X](pipelines/bvh_to_smplx/). Convert captured motion to SMPL-X and process joint rotation discontinuities.
2. [Robot retargeting](pipelines/retarget/). Transfer SMPL-X motions to the Unitree G1 with GMR, OmniRetarget, or T-pose continuation.
3. [Caption generation](docs/captioning.md). Generate short, detailed, and plain captions from motion renders.
4. [Text-to-motion training](docs/text_to_motion.md). Prepare training features, train the models, and generate motion from text.
5. [Motion tracker training](pipelines/tracking/). Train and evaluate Unitree G1 motion tracking policies.

## License

The MOTIF dataset is covered by the
[MOTIF Dataset License](https://motifdataset.github.io/license/). It is free to
use for research and, with registration, for commercial work, including model
training. You may not sell or redistribute the dataset. SMPL-X and Unitree G1
files are for non-commercial use only.

## Citation

```bibtex
@misc{bae2026motif,
  title         = {{MOTIF}: A Language-Annotated Motion Capture Dataset with Integrated Fingers},
  author        = {Bae, Jooyoung and Rho, Kyung-Rok and Lee, Chaeyoung and Kim, Seong-Woo},
  year          = {2026},
  eprint        = {2612.28923},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.28923}
}
```
