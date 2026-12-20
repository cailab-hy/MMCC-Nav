from numpy.linalg import norm
import numpy as np 
from omegaconf import OmegaConf
from crowd_sim.utils.info import *
from crowd_sim.utils.robot import Robot
from crowd_sim.utils.utils import apply_rotation
from crowd_sim.env_manager.base_managers.reward_manager import RewardManager
from shapely.geometry import Polygon, MultiPoint, Point

def get_bit_combination_value(indices, count):
    value = 0
    for j in range(len(indices)):
        if count & (1 << j):
            value += 2 ** indices[j]
    return value

def lidar_from_costmap(costmap, occ_resolution, occ_size):
    """
    costmap에서 360도 라이다 데이터를 생성합니다.
    
    Args:
        costmap: 점유도 맵 데이터
        occ_resolution: 해상도 (미터/픽셀)
        occ_size: 맵 크기 (픽셀)
    
    Returns:
        ranges: 360개 요소의 배열, 각도별 거리 데이터 (미터 단위)
    """
    center = np.array([occ_size/2, occ_size/2])
    occupied_indices = np.argwhere(costmap[0] > 0)
    
    # 360도 라이다 데이터 초기화 (11.0으로 설정)
    ranges = np.full(360, 11.0)
    
    if len(occupied_indices) == 0:
        return ranges
    
    # 중심점에서 각 점유된 픽셀까지의 거리와 각도 계산
    vectors = occupied_indices - center
    distances = np.linalg.norm(vectors, axis=1) * occ_resolution  # 미터 단위로 변환
    angles = np.degrees(np.arctan2(vectors[:, 1], vectors[:, 0]))
    
    # 각도를 0-359 범위로 정규화
    angles = (angles + 360) % 360
    angle_indices = angles.astype(int)
    
    # 각도별로 가장 가까운 거리 업데이트
    for i, (angle_idx, distance) in enumerate(zip(angle_indices, distances)):
        if distance < ranges[angle_idx]:
            ranges[angle_idx] = distance
    
    return ranges

class RLNavOriginRewardManager():
    def __init__(self,config: OmegaConf):
        self.occ_resolution = config.robot.occ.resolution
        self.timestep_penalty = config.robot.reward.timestep_penalty
        self.success_reward = config.robot.reward.success_reward
        self.collision_penalty = config.robot.reward.collision_penalty
        
        self.occ_layers = config.robot.occ.layers
        self.lidar_occ_value = config.robot.lidar_occ_value
        
        self.look_ahead_dist = config.robot.look_ahead_dist
        
        self.occ_size = config.robot.occ.map_size
        self.goal_resolution = config.robot.reward.goal_resolution  ## meter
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
        
        self.saving_dist = 4.0
        self.distance_epsilon = 20.0
        
    def pixel_to_meter(self, target_value):
        trans_value = target_value * self.occ_resolution
        return trans_value

    def meter_to_pixel(self, target_value, after_func=None):
        trans_value = target_value / self.occ_resolution
        if after_func is None:
            return trans_value
        return after_func(trans_value)
    
    def get_pixel_index_from_meter(self, x, y):
        x_pixel = self.pixel_to_meter(x)
        y_pixel = self.pixel_to_meter(y)
        return int(x_pixel), int(y_pixel)

    def reward_reset(self):
        self.global_time = 0
        self.last_path_value = 0
        # print(f"[{self.count_step}][DMReward] reset : {self.total_reward}")
        self.count_step = 0
        self.total_reward = 0.0
        self.saving_dist = None
        
    def collision_check(self, lidar):
        """
        lidar 값이 4개의 풋프린트를 잇는 폴리곤 내부에 들어온 값이 있는가 확인
        Args:
            footprint: 4x2 array, 로봇 꼭지점 위치 (x,y)
            lidar: 360 array, 0~360도를 1도마다 감지된 센서의 거리
        Returns:
            bool: True if collision detected, False otherwise
        """
        # 유효한 lidar 포인트만 필터링
        valid_mask = lidar < 0.4
        return np.any(valid_mask)
    
    def reach_goal_check(self, goal):
        """
        상대적 goal의 거리값이 0.3m 이내인 경우 True, 아닐시 False
        Args:
            goal: 2 array, 목적지 (x,y)
        Returns:
            bool: True if goal reached, False otherwise
        """
        distance = np.linalg.norm(goal)
        _done = distance < self.goal_resolution
        if _done:
            _reward = self.success_reward
        else:
            if not self.saving_dist is None:
                _reward = self.distance_epsilon * (self.saving_dist - distance)
            else:
                _reward = 0.0
        self.saving_dist = distance
        return _reward, _done
    
    def step_reward(
        self,
        obs: dict,
        robot:Robot, 
        approach:bool= False, 
        ):
        info = {}
        info['is_success'] = False
        
        costmap = obs['costmap']
        rlnav_infos = obs['rlnav_infos']
        goal = rlnav_infos[:2].reshape(2)
        velocity = rlnav_infos[2:].reshape(2)
        lidar = lidar_from_costmap(costmap, self.occ_resolution, self.occ_size)
        
        self.count_step += 1
        rs = self.timestep_penalty
        rg = 0.0
        rc = 0.0
        
        # timeout check
        self.global_time = robot.current_time 
        if self.global_time >= self.time_limit - 1:
            done = True 
            info['is_success'] = True
            info['info'] = Timeout()
            reward = rs + rg + rc
            self.total_reward += reward
            # print(f"[{self.count_step}] timeout")
            return reward, done, info

        # collision check
        if self.collision_check(lidar):
            rc = self.collision_penalty
            reward = rs + rg + rc
            done = True
            info['is_success'] = True
            info['info'] = Collision()
            self.total_reward += reward
            # print(f"[{self.count_step}] collision : {reward}")
            return reward, done, info
        
        # reaching goal
        rg, _done = self.reach_goal_check(goal)
        reward = rs + rg + rc
        self.total_reward += reward
        if _done:
            info['is_success'] = True
            info['info'] = ReachGoal()
            return reward, _done, info

        done = False
        info['info'] = Nothing()
        
        # print(f"[{self.count_step}] step_reward : {reward}, total_reward : {self.total_reward}")
        return reward, done, info
