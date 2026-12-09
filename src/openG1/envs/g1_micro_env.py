"""G1 micro standing environment (Gymnasium + MuJoCo).

The G1 micro is the 45 cm, 0.35-scale micro-servo G1 (github.com/OpenG1Humanoid/G1_micro). Every one of
its 21 actuators is a hobby servo, so every action is a position target. Actions in [-1, 1] map onto each
actuator's ctrlrange:
  * hips, knees, waist, arms -> joint angle targets
  * left/right_ankle_A, _B   -> crank angle targets of the two ankle servos in each calf (the rods turn
                                those into ankle pitch and roll, as on the robot)
The reward and the episode end are the same as OpenG1-Stand-v0, with the pelvis height window scaled to
the micro.
"""
from pathlib import Path

import numpy as np

from ..meshes import check_meshes
from .open_g1_env import OpenG1StandEnv

MICRO_XML = str(Path(__file__).resolve().parent.parent / "assets" / "g1_micro.xml")
MICRO_CAMERA = {"trackbodyid": 1, "distance": 1.1, "lookat": np.array((0.0, 0.0, 0.28)), "elevation": -15.0}


class G1MicroStandEnv(OpenG1StandEnv):
    def __init__(
        self,
        xml_file: str = MICRO_XML,
        frame_skip: int = 10,                 # 0.002 s x 10 = 50 Hz control
        healthy_z_range=(0.16, 0.42),         # pelvis height (m); the micro stands at 0.277
        healthy_reward: float = 1.0,
        upright_weight: float = 1.0,
        ctrl_cost_weight: float = 1e-3,
        reset_noise_scale: float = 0.02,
        **kwargs,
    ):
        if xml_file == MICRO_XML:
            check_meshes(MICRO_XML)
        kwargs.setdefault("default_camera_config", MICRO_CAMERA)
        super().__init__(xml_file, frame_skip, healthy_z_range, healthy_reward, upright_weight,
                         ctrl_cost_weight, reset_noise_scale, **kwargs)
