"""Default locations of the third-party checkouts and model files.

`setup_third_party.sh` creates `third_party/` next to this file. Set the
environment variables below to use checkouts that live somewhere else.
"""
import os
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
THIRD_PARTY = Path(os.environ.get("MOTIF_THIRD_PARTY", HERE / "third_party"))

GMR_ROOT = Path(os.environ.get("GMR_ROOT", THIRD_PARTY / "GMR"))
HOLOSOMA_RETARGETING = Path(os.environ.get(
    "HOLOSOMA_RETARGETING_ROOT",
    THIRD_PARTY / "holosoma/src/holosoma_retargeting/holosoma_retargeting",
))
INSPIRE_DESCRIPTION = Path(os.environ.get(
    "INSPIRE_DESCRIPTION_ROOT", THIRD_PARTY / "inspire_rh56_hand_description",
))

# smplx.create() expects <SMPLX_MODELS>/smplx/SMPLX_NEUTRAL.npz.
SMPLX_MODELS = REPO / "models"
# 29-DoF G1 used by GMR: 7 floating-base values followed by 29 joint angles.
GMR_G1_XML = GMR_ROOT / "assets/unitree_g1/g1_mocap_29dof.xml"
# 29-DoF G1 used by the interaction-mesh solver (same joints, other collision geometry).
HOLOSOMA_G1_URDF = HOLOSOMA_RETARGETING / "models/g1/g1_29dof.urdf"
# Joint tree of the G1 with Inspire RH56 hands: defines the 60 qpos channels.
INSPIRE_XML = HERE / "assets/g1_inspire_rh56_kinematic.xml"
INSPIRE_HAND_URDFS = INSPIRE_DESCRIPTION / "urdf/reference"
