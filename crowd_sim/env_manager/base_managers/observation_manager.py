import numpy as np 
from omegaconf import OmegaConf
from typing import List
from crowd_sim.utils.robot import Robot
from crowd_sim.utils.human import Human
from crowd_sim.utils.utils import MAPInfo

class ObservationManager():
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
        if is_reset:
            robot.stack_ogms.clear()
            robot.stacked_scan.clear()
            robot.stacked_angles.clear()
        ranges, angles, which_visible = robot.compute_scan(humans = humans, map_info = map_info)
        occ = robot.lidar_to_occ(ranges, angles)
        robot_tf = robot.compute_robot_tf(select_robot_tf = ['subgoal', 'vel', 'radius'])
        return {'occ': occ,
                'robot_tf': robot_tf,
                }, which_visible
