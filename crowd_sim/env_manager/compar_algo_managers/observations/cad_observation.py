import numpy as np 
from omegaconf import OmegaConf
from typing import List
from crowd_sim.utils.robot import Robot
from crowd_sim.utils.human import Human
from crowd_sim.utils.utils import MAPInfo
from collections import deque


class CollisionAvoidanceDataMapObservation():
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
        is_reset: bool  = False
        ):
        
        occ, which_visible = robot.update_observations(
            humans = humans,
            map_info = map_info,
            get_static = False,
            is_reset = is_reset
        )
        return occ, which_visible