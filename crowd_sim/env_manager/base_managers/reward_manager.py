from numpy.linalg import norm
import numpy as np 
from omegaconf import OmegaConf
from crowd_sim.utils.info import *
from crowd_sim.utils.robot import Robot
from crowd_sim.utils.utils import apply_rotation
from shapely.geometry import Polygon, MultiPoint

class RewardManager():
    """
    Base Reward Manager
    """
    def __init__(self,config: OmegaConf):
        self.config = config 
        self.discomfort_dist = config.robot.reward.discomfort_dist
        self.discomfort_penalty_factor = config.robot.reward.discomfort_penalty_factor
        self.success_reward = config.robot.reward.success_reward
        self.collision_penalty = config.robot.reward.collision_penalty
        self.timeout_penalty = config.robot.reward.timeout_penalty
        self.kinematics = config.robot.kinematics

        self.time_limit = config.env.time_limit
        self.time_step = config.env.time_step
        self.global_time = 0
    

    def reward_reset(
        self,
        robot:Robot
        ):
        self.global_time = 0
        self.potential = -abs(np.linalg.norm(np.array([robot.px, robot.py]) - np.array([robot.gx, robot.gy])))
        
    def step_reward(
        self,
        robot:Robot, 
        approach:bool= False, 
        ):
        
        collision = False
        min_scan = np.min(robot.scan)
        robot_radius = robot.radius
        scan = robot.scan
        angles = robot.angles
        px = robot.px
        py = robot.py
        x_ray_ends = scan * np.cos(angles) + px
        y_ray_ends = scan * np.sin(angles) + py
        scan_pose = np.concatenate([x_ray_ends[:,None], y_ray_ends[:,None]], axis = -1)
        scan_points = MultiPoint(scan_pose)
        angle = robot.theta

        robot_r = [] 
        for vert in robot.footprint:
            rotated_vert = apply_rotation(np.array([vert[0], vert[1]]), angle)
            robot_r.append([rotated_vert[0] + px, rotated_vert[1] + py])
        
        footprint_polygon = Polygon(robot_r)

        for point in scan_points.geoms:
            if footprint_polygon.contains(point):
                collision = True
                break 
                
        reaching_goal = norm(np.array((px, py)) - np.array(robot.get_goal_position())) <= robot_radius
        self.global_time += self.time_step 
        reward = 0

        if self.global_time >= self.time_limit - 1:
            done = True 
            info = Timeout()
            reward = self.timeout_penalty
                
        elif collision:
            reward = self.collision_penalty
            done = True
            info = Collision()
            
        elif reaching_goal:
            done = True 
            reward = self.success_reward
            info = ReachGoal()

        elif min_scan < self.discomfort_dist:
            reward = (min_scan - self.discomfort_dist) * self.discomfort_penalty_factor * self.time_step
            done = False 
            info = Discomfort(min_scan)

        else:
            if approach:
                potential_cur = np.linalg.norm(
                    np.array([px, py]) - np.array(robot.get_goal_position()))
                reward = 2 * (-abs(potential_cur) - self.potential)
                self.potential = -abs(potential_cur)
                
            done = False
            info = Nothing()
            
        return reward, done, info