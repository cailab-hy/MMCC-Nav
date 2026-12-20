import numpy as np 
from omegaconf import OmegaConf
from typing import List
from crowd_sim.utils.robot import Robot
from crowd_sim.utils.human import Human
from crowd_sim.utils.utils import MAPInfo
from collections import deque


class RLNavOriginObservation():
    """
    Base Observation Manager
    """

    def __init__(self, config: OmegaConf):
        self.config = config

    def __call__(
        self, 
        robot: Robot,
        humans: List[Human],
        map_info: MAPInfo,
        is_train: bool = True,
        is_reset: bool  = False
        ):
        
        obs, which_visible = robot.update_rlnav_origin_observations(
            humans = humans,
            map_info = map_info,
            get_static = True,
            is_train = is_train,
            is_reset = is_reset
        )
        return obs, which_visible