from numpy.linalg import norm
import numpy as np 
from omegaconf import OmegaConf
from crowd_sim.utils.info import *
from crowd_sim.utils.robot import Robot
from crowd_sim.utils.utils import apply_rotation
from crowd_sim.env_manager.base_managers.reward_manager import RewardManager
from shapely.geometry import Polygon, MultiPoint

def get_bit_combination_value(indices, count):
    value = 0
    for j in range(len(indices)):
        if count & (1 << j):
            value += 2 ** indices[j]
    return value

class CollisionAvoidanceDataMapRewardManager():
    def __init__(self,config: OmegaConf):
        self.occ_resolution = config.robot.occ.resolution
        self.path_approach_reward = config.robot.reward.path_approach_reward
        self.timestep_penalty = config.robot.reward.timestep_penalty
        self.success_reward = config.robot.reward.success_reward
        self.collision_penalty = config.robot.reward.collision_penalty
        self.cte_reward = config.robot.reward.cte_reward
        self.cte_threashold = config.robot.reward.cte_threashold
        self.cte_threashold_in_pixel = self.meter_to_pixel(self.cte_threashold)
        self.safety_penalty = config.robot.reward.safety_penalty
        self.safety_distance = config.robot.reward.safety_distance
        self.safety_distance_in_pixel = self.meter_to_pixel(self.safety_distance)

        self.occ_layers = config.robot.occ.layers
        self.lidar_occ_value = config.robot.lidar_occ_value
        self.stacked_lidar_1_occ_value = config.robot.lidar_occ_value
        self.stacked_lidar_2_occ_value = config.robot.lidar_occ_value
        self.stacked_lidar_3_occ_value = config.robot.lidar_occ_value
        self.stacked_lidar_4_occ_value = config.robot.lidar_occ_value
        self.footprint_occ_value = config.robot.footprint_occ_value
        self.path_bit_idx = config.robot.path_bit_idx
        self.goal_occ_value = config.robot.goal_occ_value
        self.subgoal_occ_value = config.robot.subgoal_occ_value
        self.path_min_occ_value = int(2 ** min(self.path_bit_idx))
        self.last_path_value = self.path_min_occ_value

        self.look_ahead_dist = config.robot.look_ahead_dist
        self.use_subgoal = config.robot.use_subgoal
        self.update_approach_reward = self.reward_subgoal if self.use_subgoal else self.reward_path

        self.occ_size = config.robot.occ.map_size
        goal_resolution = config.robot.reward.goal_resolution  ## meter
        self.reached_resolution_in_pixel = self.meter_to_pixel(goal_resolution, after_func=round)  # ((meter)*(pixel/meter))
        self.occ_center = np.array([0, round(self.occ_size/2), round(self.occ_size/2)])
        np.set_printoptions(threshold=np.inf)
        
        self.config = config 
        self.kinematics = config.robot.kinematics

        self.time_limit = config.env.time_limit
        self.time_step = config.env.time_step
        self.global_time = 0

        self.epsilon = 1e-5
        self.total_reward = 0.0
        self.gamma = 0.99
        self.count_step = 0

        self.path_bit_indexes = [get_bit_combination_value(self.path_bit_idx, i) for i in range(1,2**len(self.path_bit_idx))]

    def pixel_to_meter(self, target_value):
        trans_value = target_value * self.occ_resolution
        return trans_value

    def meter_to_pixel(self, target_value, after_func=None):
        trans_value = target_value / self.occ_resolution
        if after_func is None:
            return trans_value
        return after_func(trans_value)

    def reward_reset(self):
        self.global_time = 0
        self.last_path_value = self.path_min_occ_value
        # print(f"[{self.count_step}][DMReward] reset : {self.total_reward}")
        self.count_step = 0
        self.total_reward = 0.0

    def step_reward(
        self,
        occ: np.ndarray,
        robot:Robot, 
        approach:bool= False, 
        ):
        info = {}
        info['is_success'] = False
        
        ## 
        occs = []
        for i, layer in enumerate(self.occ_layers):
            if layer == 'path':
                path_occ = occ[i].astype(np.uint8)
            else:
                occ_value = getattr(self, f'{layer}_occ_value')
                if layer == 'lidar':
                    lidar_occ = (occ[i] * occ_value).astype(np.uint8)
                elif layer == 'subgoal':
                    subgoal_occ = (occ[i] * occ_value).astype(np.uint8)
                elif layer == 'goal':
                    goal_occ = (occ[i] * occ_value).astype(np.uint8)
                elif layer == 'footprint':
                    footprint_occ = (occ[i] * occ_value).astype(np.uint8)
                elif 'stacked_lidar' in layer:
                    pass
                else:
                    raise ValueError(f"Invalid layer: {layer}")
        # Sum all layers for reward calculation
        reward_occ = sum([x for x in [lidar_occ, path_occ, subgoal_occ, goal_occ, footprint_occ] if x is not None])
        reward_occ = reward_occ[None]
        
        self.count_step += 1
        reward = 0.0
        # timeout check
        self.global_time = robot.current_time 
        if self.global_time >= self.time_limit - 1:
            done = True 
            info['is_success'] = True
            info['info'] = Timeout()
            self.total_reward += reward
            # print(f"[{self.count_step}][DMReward] timeout")
            return reward, done, info

        # collision check
        collision_value = self.lidar_occ_value + self.footprint_occ_value
        is_collision = len(np.argwhere(reward_occ & collision_value == collision_value)) > 0
        if is_collision:
            reward += self.collision_penalty
            done = True
            info['is_success'] = True
            info['info'] = Collision()
            self.total_reward += reward
            # print(f"[{self.count_step}][DMReward] collision : {reward}")
            return reward, done, info
        
        # reaching goal
        goal_occ = goal_occ[None]
        goal_in_occ = np.argwhere((goal_occ & self.goal_occ_value) == self.goal_occ_value)
        is_reached_goal = False
        dist_cell = 0.0
        if len(goal_in_occ) == 1:
            dist_cell = np.linalg.norm(goal_in_occ[0] - self.occ_center)  # pixel
            is_reached_goal = dist_cell < self.reached_resolution_in_pixel
        if is_reached_goal:
            done = True 
            reward += self.success_reward
            info['is_success'] = True
            info['info'] = ReachGoal()
            self.total_reward += reward
            # print(f"[{self.count_step}][DMReward] reach : {dist_cell}")
            return reward, done, info

        done = False
        info['info'] = Nothing()

        # approaching
        reward += self.update_approach_reward(reward_occ, path_occ[None])
        
        # cte
        reward += self.reward_cte(path_occ[None])

        # safety
        reward += self.reward_safety(lidar_occ)
        self.total_reward += reward
        return reward, done, info

    def reward_cte(self, path_occ) -> float:
        reward = 0.0
        ## find path indexes.. (not empty in path occ)
        path_indices = np.argwhere((path_occ ^ 0) != 0)
        success, (dist, _, _) = \
            self.get_closest_index_from_center(
                path_occ, path_indices
            )
        if success:
            if dist < self.cte_threashold:
                reward = self.cte_reward
                # print(f"[{self.count_step}][DMReward] cte : {dist}/{self.cte_threashold}")
        return reward
    
    def reward_safety(self, lidar_occ):
        reward = 0.0
        lidar_indices = np.argwhere((lidar_occ & self.lidar_occ_value == self.lidar_occ_value))
        if len(lidar_indices) == 0:
            return reward
        distances = np.linalg.norm(self.pixel_to_meter(lidar_indices - self.occ_center[1:]), axis=1)
        min_dist = min(distances)
        if min_dist < self.safety_distance:
            reward = self.safety_penalty
            # print(f"[{self.count_step}][DMReward] safety min dist : {min_dist}/{self.safety_distance}")
        return reward

    def reward_subgoal(self, occ, path_occ) -> float:
        path_only_occ = path_occ

        subgoal_indices = np.argwhere((occ & self.subgoal_occ_value) == self.subgoal_occ_value)
        # print(f"subgoal_indices: {subgoal_indices}")
        dist_cell = 0.0
        reward = self.timestep_penalty
        if len(subgoal_indices) == 1:  ## subgoal is in sight
            dist_cell = np.linalg.norm(subgoal_indices[0] - self.occ_center)  # pixel
            dist_ = self.pixel_to_meter(dist_cell)
            subgoal_path_value = path_only_occ[0, subgoal_indices[0][1], subgoal_indices[0][2]]
            if self.last_path_value < subgoal_path_value:
                # print(f"[{self.count_step}][DMReward] approach subgoal : {self.last_path_value} to {subgoal_path_value}")
                self.last_path_value = max(subgoal_path_value, self.last_path_value)
                reward = self.path_approach_reward
            else:
                reward = self.timestep_penalty
        else:  ## subgoal is out of sight
            reward = -0.3
            # print(f"[{self.count_step}][DMReward] approach subgoal : {reward}")
        return reward

    def reward_path(self, occ, path_occ) -> float:
        reward = -1.0
        # path_only_occ = occ & (self.lidar_occ_value | self.footprint_occ_value | self.goal_occ_value)
        path_only_occ = path_occ
        occ -= path_only_occ
        path_indices = np.argwhere((occ >= self.path_min_occ_value) & (occ <= self.path_max_occ_value))
        
        suc, (dist_, point_, value_) = self.get_closest_index_from_center(occ, path_indices)
        if not suc:
            return reward
        reward = 0.0
        if value_ > self.last_path_value:
            self.last_path_value = max(value_, self.last_path_value)
            reward = self.path_approach_reward
        # print("[%s][DMReward] approach path : "%self.count_step, reward)
        return reward

    def get_closest_index_from_center(
        self,
        occ: np.ndarray,
        target_positions: np.ndarray
        ) -> tuple((bool, tuple)):
        success = False
        if len(target_positions) == 0:
            return (success, (None, None, None))
        distances = np.linalg.norm(target_positions - self.occ_center, axis=1)  # pixel
        closest_index = np.argmin(distances)
        closest_distance = distances[closest_index] * self.occ_resolution  # (pixel) * (m/pixel) = m
        closest_point = target_positions[closest_index]
        closest_value = occ[0, closest_point[1], closest_point[2]]
        success = True
        return (success, (closest_distance, closest_point, closest_value))
