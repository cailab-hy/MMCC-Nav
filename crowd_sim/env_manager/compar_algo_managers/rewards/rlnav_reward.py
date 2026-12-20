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

class RLNavRewardManager():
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
    
    def get_pixel_index_from_meter(self, x, y):
        x_pixel = self.pixel_to_meter(x)
        y_pixel = self.pixel_to_meter(y)
        return int(x_pixel), int(y_pixel)

    def reward_reset(self):
        self.global_time = 0
        self.last_path_value = self.path_min_occ_value
        # print(f"[{self.count_step}][DMReward] reset : {self.total_reward}")
        self.count_step = 0
        self.total_reward = 0.0
        
    def collision_check(self, footprint, lidar):
        """
        lidar 값이 4개의 풋프린트를 잇는 폴리곤 내부에 들어온 값이 있는가 확인
        Args:
            footprint: 4x2 array, 로봇 꼭지점 위치 (x,y)
            lidar: 360 array, 0~360도를 1도마다 감지된 센서의 거리
        Returns:
            bool: True if collision detected, False otherwise
        """
        # footprint로 폴리곤 생성 (캐싱)
        if not hasattr(self, '_cached_polygon') or not np.array_equal(self._cached_footprint, footprint):
            self._cached_polygon = Polygon(footprint)
            self._cached_footprint = footprint.copy()
        
        polygon = self._cached_polygon
        
        # 유효한 lidar 포인트만 필터링
        valid_mask = lidar < float('inf')
        if not np.any(valid_mask):
            return False
        
        # 벡터화된 좌표 계산
        valid_indices = np.where(valid_mask)[0]
        angles = np.radians(valid_indices)
        distances = lidar[valid_mask]
        
        x_coords = distances * np.cos(angles)
        y_coords = distances * np.sin(angles)
        
        # 벡터화된 포인트 생성
        points = [Point(x, y) for x, y in zip(x_coords, y_coords)]
        
        # 폴리곤 내부 검사 (벡터화)
        contains_mask = [polygon.contains(point) for point in points]
        return np.any(contains_mask)
    
    def reach_goal_check(self, goal):
        """
        상대적 goal의 거리값이 0.3m 이내인 경우 True, 아닐시 False
        Args:
            goal: 2 array, 목적지 (x,y)
        Returns:
            bool: True if goal reached, False otherwise
        """
        distance = np.linalg.norm(goal)
        return distance <= 0.3
    
    def approach_check(self, path, subgoal):
        """
        subgoal 정보와 path 정보를 토대로 subgoal이 최초로 지나간 인덱스를 기록해두었다가
        방금 지나간 인덱스가 기존 인덱스 다음 인덱스인 경우 True, 아닌 경우 False
        Args:
            path: 5x3 array, (x,y,index) 형태의 5개 포인트
            subgoal: 2 array, 중간 goal 값 (x,y)
        Returns:
            bool: True if approaching next index, False otherwise
        """
        # 벡터화된 거리 계산
        path_xy = path[:, :2]
        distances = np.linalg.norm(path_xy - subgoal, axis=1)
        closest_index = path[np.argmin(distances), 2]
        
        # 현재 subgoal이 지나간 인덱스가 이전보다 큰지 확인
        if not hasattr(self, 'last_path_value'):
            self.last_path_value = closest_index
            return False
        
        # 다음 인덱스로 진행했는지 확인
        if closest_index is not None and self.last_path_value is not None:
            if closest_index > self.last_path_value:
                # print("================================================")
                # print(f"[{self.count_step}] path : {path}")
                # print(f"[{self.count_step}] approaching next index : {self.last_path_value} -> {closest_index}")
                self.last_path_value = closest_index
                return True
        
        return False
    
    def cte_check(self, path):
        """
        path를 토대로 로봇 중심점(0,0)에서 가장 가까운 두 점을 이은 직선에
        (0,0)에서 내린 수선의 발의 길이를 cte로 계산하고, 0.5m 안쪽일 경우 True
        Args:
            path: 5x3 array, (x,y,index) 형태의 5개 포인트
        Returns:
            bool: True if CTE <= 0.5m, False otherwise
        """
        if len(path) < 2:
            return False
        
        # 중심점 (0,0)에서 가장 가까운 두 점 찾기
        min_dist = float('inf')
        # closest_points = None
        
        for i in range(len(path) - 1):
            p1 = path[i][:2]  # (x, y)
            p2 = path[i+1][:2]  # (x, y)
            
            # 두 점 사이의 선분과 중심점 사이의 거리 계산
            # 점-선분 거리 공식 사용
            v = p2 - p1
            w = np.array([0, 0]) - p1
            
            c1 = np.dot(w, v)
            if c1 <= 0:
                dist = np.linalg.norm(np.array([0, 0]) - p1)
            else:
                c2 = np.dot(v, v)
                if c2 <= c1:
                    dist = np.linalg.norm(np.array([0, 0]) - p2)
                else:
                    b = c1 / c2
                    pb = p1 + b * v
                    dist = np.linalg.norm(np.array([0, 0]) - pb)
            
            if dist < min_dist:
                min_dist = dist
                # closest_points = (p1, p2)
        
        # CTE가 0.5m 이내인지 확인
        return min_dist <= 0.5
    
    def safety_check(self, footprint, lidar):
        """
        중심점에서부터 가장 가까운 Lidar 포인트의 거리값이 0.9m 이내인 경우 True
        Args:
            footprint: 4x2 array, 로봇 꼭지점 위치 (x,y) (사용하지 않음)
            lidar: 360 array, 0~360도를 1도마다 감지된 센서의 거리
        Returns:
            bool: True if safety distance violated, False otherwise
        """
        # 유효한 lidar 거리값만 필터링
        valid_mask = lidar < float('inf')
        if not np.any(valid_mask):
            return False
        
        # 벡터화된 최솟값 계산
        min_distance = np.min(lidar[valid_mask])
        return min_distance <= 0.9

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
        path = rlnav_infos[:15].reshape(5,3)
        goal = rlnav_infos[15:17].reshape(2)
        subgoal = rlnav_infos[17:19].reshape(2)
        footprint = rlnav_infos[19:].reshape(4,2)
        lidar = lidar_from_costmap(costmap, self.occ_resolution, self.occ_size)
        
        self.count_step += 1
        reward = 0.0
        
        # print("================================================")
        # print(f"[{self.count_step}] info : {rlnav_infos}")
        # print(f"[{self.count_step}] path : {path}")
        # print(f"[{self.count_step}] goal : {goal}")
        # print(f"[{self.count_step}] subgoal : {subgoal}")
        # print(f"[{self.count_step}] lidar : {lidar}")
        # timeout check
        self.global_time = robot.current_time 
        if self.global_time >= self.time_limit - 1:
            done = True 
            info['is_success'] = True
            info['info'] = Timeout()
            self.total_reward += reward
            # print(f"[{self.count_step}] timeout")
            return reward, done, info

        # collision check
        if self.collision_check(footprint, lidar):
            reward += self.collision_penalty
            done = True
            info['is_success'] = True
            info['info'] = Collision()
            self.total_reward += reward
            # print(f"[{self.count_step}] collision : {reward}")
            return reward, done, info
        
        # reaching goal
        if self.reach_goal_check(goal):
            done = True 
            reward += self.success_reward
            info['is_success'] = True
            info['info'] = ReachGoal()
            self.total_reward += reward
            # print(f"[{self.count_step}] reached goal : {reward}")
            return reward, done, info

        done = False
        info['info'] = Nothing()

        # approaching
        if self.approach_check(path, subgoal):
            reward += self.path_approach_reward
            # print(f"[{self.count_step}] approach 1step : {reward}")
        
        # cte
        if self.cte_check(path):
            reward += self.cte_reward
            # print(f"[{self.count_step}] inside cte threshold : {reward}")

        # safety
        if self.safety_check(footprint, lidar):
            reward += self.safety_penalty
            # print(f"[{self.count_step}] safety penalty, check around robot : {reward}")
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
