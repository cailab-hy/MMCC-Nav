import time
from crowd_sim.utils.agent import Agent
from crowd_sim.utils.human import Human
from omegaconf import OmegaConf
import numpy as np 
from typing import Tuple, List, Union
from crowd_sim.policy.policy_factory import policy_factory
from crowd_sim.utils.utils import (
MAPInfo
)
from crowd_sim.utils.action import ActionRot
from datamap2d import (
    LayeredDataMap,
    render_contours_in_lidar, 
    CSimAgent,
    PurePursuit,
)
from copy import deepcopy
from ccad_2d.pose2d import (
    apply_tf_to_pose,
    apply_tf_to_poses
)
from collections import deque
import functools

def timing_decorator(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        if hasattr(wrapper, 'call_count'):
            wrapper.call_count += 1
            wrapper.total_time += end_time - start_time
        else:
            wrapper.call_count = 1
            wrapper.total_time = end_time - start_time
        
        if wrapper.call_count % 100 == 0:  # 100번마다 평균 시간 출력
            avg_time = wrapper.total_time / wrapper.call_count
            print(f"{func.__name__}: 평균 실행 시간 = {avg_time:.6f}초 (총 {wrapper.call_count}번 호출)")
        
        return result
    return wrapper

def get_bit_combination_value(indices, count):
    value = 0
    for j in range(len(indices)):
        if count & (1 << j):
            value += 2 ** indices[j]
    return value

# @timing_decorator
def get_n_closest_indexed_path(
    path : np.ndarray, 
    n : int, 
    center : np.ndarray=np.array([0.0, 0.0])
):
    lpb = len(path)
    # 인덱스 배열을 미리 생성하여 재사용
    if not hasattr(get_n_closest_indexed_path, '_index_cache') or get_n_closest_indexed_path._index_cache.shape[0] != lpb:
        get_n_closest_indexed_path._index_cache = np.arange(lpb)[:, None]
    
    indices = get_n_closest_indexed_path._index_cache
    dist = 10.0
    closest_idx = 0
    distances = np.linalg.norm(path[:, :2] - center, axis=1)
    for i, d in enumerate(reversed(distances)):
        if d < dist:
            dist = d
            closest_idx = lpb - 1 - i
        else:
            break
    if closest_idx < lpb - n:
        closest_n_indexed_path = np.concatenate([path[closest_idx:closest_idx+n], indices[closest_idx:closest_idx+n]], axis=1)
    else:
        closest_n_indexed_path = np.concatenate([path[lpb-n:], indices[lpb-n:]], axis=1)
    return closest_n_indexed_path

def get_sampled_path(path: np.ndarray, n: int):
    p_len = len(path)
    if p_len <= n:
        # path가 n보다 작거나 같으면 그대로 사용
        return path.copy()
    else:
        # path가 n보다 크면 균등하게 나누되 시작점과 끝점 포함
        # n-1 구간으로 나누어 n개의 점 생성
        indices = np.linspace(0, p_len-1, n, dtype=int)
        sampled_path = path[indices]
        return sampled_path

class Robot(Agent):
    footprint = np.array([
        [-0.475, -0.355], [-0.475, 0.355], [0.201, 0.355], [0.201, -0.355]
    ])
    width = np.max(footprint[:, 0]) - np.min(footprint[:, 0])
    height = np.max(footprint[:, 1]) - np.min(footprint[:, 1])
    robot_radius = np.hypot(width , height)/2
    radius = robot_radius + 0.3
    def __init__(self, config: OmegaConf, section:str = 'robot'):
        super().__init__(config, section)

        ### configs
        self.range_max = config.robot.scan.max_range
        self.n_angles = config.robot.scan.n_angles
        self.scan_min_angle = config.robot.scan.scan_min_angle
        self.scan_max_angle = config.robot.scan.scan_max_angle
        self.scan_increment = config.robot.scan.scan_increment
        self.add_scan_noise = config.robot.scan.add_scan_noise
        self.scan_noise_std_range = config.robot.scan.scan_noise_std
        self.path_bit_idx = np.array(config.robot.path_bit_idx, dtype=np.uint8)
        self.path_bit_values = [get_bit_combination_value(self.path_bit_idx, i) for i in range(1,2**len(self.path_bit_idx))]  # (15,)
        
        self.scan_noise_std = None

        self.epsilon = 1e-5

        self.policy = policy_factory[config.robot.policy_name](config)
        self.policy.time_step = config.env.time_step
        self.path = None
        self.local_path = None
        self.sampled_path = None
        self.local_sampled_path = None
        self.subgoal = None
        self.current_time = 0
        self.return_rgb_array = False
        self.scan = None
        self.angles = None
        self.pure_pursuit = PurePursuit(look_ahead_dist = config.robot.look_ahead_dist)
        self.occ_layers = config.robot.occ.layers
        
        ## calcuate map and resolution size 
        occ_map_size = config.robot.occ.map_size  ## (pixel scale)
        occ_map_resolution = config.robot.occ.resolution  ## (meter scale)
        map_size = occ_map_size * occ_map_resolution  ## (meter scale)
        self.map_size = map_size
        self.map_size_pixel = occ_map_size

        self.occ_map = LayeredDataMap(
                        xy_resolution = occ_map_resolution,
                        map_size = map_size
                       )
        self.footprint_occ = None
        self.stacked_lidar_num = len([layer for layer in self.occ_layers if 'lidar' in layer])
        self.stacking_term = 4
        if self.stacked_lidar_num > 0:
            self.stacked_lidar_occ = np.zeros((self.stacked_lidar_num * self.stacking_term, occ_map_size, occ_map_size), dtype=np.float32)

        # 캐싱을 위한 속성들
        self._cached_lidar_data = None
        self._cached_lidar_timestamp = None
        self._cached_path_th = None
        self._cached_sampled_path_th = None
        self.discrete_velocity = [
            (0.3, -0.3), (0.3, 0.0), (0.3, 0.3),
            (0.0, -0.3), (0.0, 0.0), (0.0, 0.3),
            (-0.15, -0.3), (-0.15, 0.0), (-0.15, 0.3),
        ]

    def _update_subgoal_occ(self) -> np.ndarray:
        subgoal_occ = self.occ_map.generate_point_to_grid_map(
                self.local_subgoal.astype(np.double)
                )  # (1, map_size, map_size), dtype=np.float32
        return subgoal_occ

    def _update_goal_occ(self) -> np.ndarray:
        goal_occ = self.occ_map.generate_point_to_grid_map(
                self.local_path[-1].astype(np.double)
                )  # (1, map_size, map_size), dtype=np.float32
        return goal_occ
    
    def _update_path_occ(self) -> np.ndarray:
        if len(self.local_path) == 0:
            print("[Robot] update guide with path is empty local path, empty occ")
            raise ValueError()
        ## single channel
        path_occ = self.occ_map.generate_path_to_grid_map_using_bit_idx(
                self.local_path.astype(np.double), 
                self.path_bit_idx
                )  # (max_bit_complex, map_size, map_size), dtype=np.float32
        path_occ = np.sum([p * self.path_bit_values[i] for i, p in enumerate(path_occ)], axis=0)
        return path_occ

    def _update_lidar_occ(self) -> np.ndarray:
        ranges = self._ranges
        angles = self._angles
        lidar_occ = np.fliplr(self.occ_map.generate_lidar_to_grid_map(
                ranges.astype(np.double), 
                angles.astype(np.double), 
                self.range_max
                )
            )  # (1, map_size, map_size), dtype=np.float32
        if self.is_reset:
            self.stacked_lidar_occ = np.concatenate([lidar_occ[None] for _ in range(self.stacked_lidar_num * self.stacking_term)], axis=0)
            self.is_reset = False
        else:
            self.stacked_lidar_occ[1:] = self.stacked_lidar_occ[:-1]  # shift stacked lidar occ
            self.stacked_lidar_occ[0] = lidar_occ
        return lidar_occ

    def _update_footprint_occ(self) -> np.ndarray:
        if self.footprint_occ is None:
            footprint_occ = self.occ_map.generate_square_footprint_to_grid_map(self.footprint)
            self.footprint_occ = np.fliplr(np.flipud(footprint_occ))
        return self.footprint_occ
    
    def _update_stacked_lidar_1_occ(self) -> np.ndarray:
        return self.stacked_lidar_occ[1*self.stacking_term-1]    
    
    def _update_stacked_lidar_2_occ(self) -> np.ndarray:
        return self.stacked_lidar_occ[2*self.stacking_term-1]
    
    def _update_stacked_lidar_3_occ(self) -> np.ndarray:
        return self.stacked_lidar_occ[3*self.stacking_term-1]
    
    def _update_stacked_lidar_4_occ(self) -> np.ndarray:
        return self.stacked_lidar_occ[4*self.stacking_term-1]
    
    def update_observations(
        self, 
        humans: Union[List[Human], List], 
        map_info: Union[MAPInfo, np.ndarray],
        get_static: bool = False,
        is_reset: bool = False,
    ):
        if is_reset:
            self._ranges = None
            self._angles = None
            self.is_reset = True
            occ_maps = []
            for layer in self.occ_layers:
                occ_maps.append(np.zeros((1, self.map_size_pixel, self.map_size_pixel), dtype=np.float32))
            return np.concatenate(occ_maps, axis=0), []
        else:
            ## update scan
            ranges, angles, which_visible = self.compute_scan(
                humans = humans,
                map_info = map_info,
                get_static = get_static
            )
            self._ranges = ranges
            self._angles = angles
            
            # t1 = time.time()
                
            ## update local path and subgoal
            self.transform_local_coordinate_path()
            self.update_local_subgoal()
            
            occ_maps = []
            
            # Iterate over each layer specified in the config
            for layer in self.occ_layers:
                # Construct the method name dynamically
                method_name = f"_update_{layer}_occ"
                # Get the method from the current instance
                method = getattr(self, method_name, None)
                if method:
                    # Call the method and append the result to occ_maps
                    occ_maps.append(method()[None])
                else:
                    raise NotImplementedError(f"Method {method_name} not implemented, please check the config file and method names.")
            
            # Concatenate all occupancy maps along the first axis
            multi_channel_occ = np.concatenate(occ_maps, axis=0)
            # t2 = time.time()
            # print(f"cycle time for update Data Map : {t2 - t1}")
            return multi_channel_occ, which_visible
    
    def update_rlnav_observations(
        self, 
        humans: Union[List[Human], List], 
        map_info: Union[MAPInfo, np.ndarray],
        get_static: bool = False, 
        is_reset: bool = False,
    ):
        if is_reset:
            self._ranges = None
            self._angles = None
            self.is_reset = True
            costmap = np.zeros((1, self.map_size_pixel, self.map_size_pixel), dtype=np.float32)
            # path(5, 3) = 15개: -1로 설정
            path_part = np.full(15, -1, dtype=np.float32)
            # goal(2): 10e5로 설정  
            goal_part = np.full(2, 10e5, dtype=np.float32)
            # subgoal(2): 10e5로 설정
            subgoal_part = np.full(2, 10e5, dtype=np.float32)
            # footprint(4, 2) = 8개: self.footprint.reshape(-1)로 설정
            footprint_part = self.footprint.reshape(-1).astype(np.float32)
            
            rlnav_infos = np.concatenate([path_part, goal_part, subgoal_part, footprint_part])
            return {'costmap': costmap, 'rlnav_infos': rlnav_infos}, []
        else:
            ## update scan
            ranges, angles, which_visible = self.compute_scan(
                humans = humans,
                map_info = map_info,
                get_static = get_static
            )
            self._ranges = ranges
            self._angles = angles
                
            ## update local path and subgoal
            # self.transform_local_coordinate_sampled_path()
            self.transform_local_coordinate_path()
            self.update_local_subgoal()
            
            occ_maps = []
            for layer in self.occ_layers:
                method_name = f"_update_{layer}_occ"
                method = getattr(self, method_name, None)
                if method:
                    occ_maps.append(method()[None])
                else:
                    raise NotImplementedError(f"Method {method_name} not implemented, please check the config file and method names.")
            
            # Concatenate all occupancy maps along the first axis
            multi_channel_occ = np.concatenate(occ_maps, axis=0)
            path = self.get_sampled_n_indexed_path(5).reshape(-1)  # (5, 3) -> (15,)
            goal = self.local_sampled_path[-1].reshape(-1)  # (2,)
            subgoal = self.local_subgoal.reshape(-1)  # (2,)
            footprint = self.footprint.reshape(-1)  # (4, 2) -> (8,)
            rlnav_infos = np.concatenate([path, goal, subgoal, footprint], axis=0, dtype=np.float32)
            obs = {'costmap': multi_channel_occ[0][None], 'rlnav_infos': rlnav_infos}
            return obs, which_visible
    
    def update_rlnav_origin_observations(
        self, 
        humans: Union[List[Human], List], 
        map_info: Union[MAPInfo, np.ndarray],
        get_static: bool = False, 
        is_train: bool = True, 
        is_reset: bool = False,
    ):
        if is_reset:
            self._ranges = None
            self._angles = None
            self.is_reset = True
            self.action = None
            costmap = np.zeros((1, self.map_size_pixel, self.map_size_pixel), dtype=np.float32)
            rlnav_infos = np.ones(2+2, dtype=np.float32) * 10 ## goal(2), velocity(2)
            return {'costmap': costmap, 'rlnav_infos': rlnav_infos}, []
        else:
            ## update scan
            ranges, angles, which_visible = self.compute_scan(
                humans = humans,
                map_info = map_info,
                get_static = get_static
            )
            self._ranges = ranges
            self._angles = angles
                
            ## update local path and subgoal
            self.transform_local_coordinate_sampled_path()
            self.update_local_subgoal()
            
            occ_maps = []
            for layer in self.occ_layers:
                method_name = f"_update_{layer}_occ"
                method = getattr(self, method_name, None)
                if method:
                    occ_maps.append(method()[None])
                else:
                    raise NotImplementedError(f"Method {method_name} not implemented, please check the config file and method names.")
            
            # Concatenate all occupancy maps along the first axis
            multi_channel_occ = np.concatenate(occ_maps, axis=0)
            if is_train:
                goal = self.local_sampled_path[-1].reshape(-1)  # (2,)
                linvel, angvel = self.update_velocity(self.action)
                velocity = np.array([linvel, angvel])
            else:
                goal = self.local_subgoal.reshape(-1)  # (2,)
                velocity = np.array([0.0, 0.0])
            rlnav_infos = np.concatenate([goal, velocity], axis=0, dtype=np.float32)
            obs = {'costmap': multi_channel_occ, 'rlnav_infos': rlnav_infos}
            return obs, which_visible
        
    def update_velocity(self, action: ActionRot):
        if action is None:
            return 0.0, 0.0
        linvel, angvel = action.v, action.r
        return linvel, angvel

    def set_path(self, path:np.ndarray):
        self.path = path.astype(np.float32)
        self.sampled_path = get_sampled_path(path, 16)

    def _get_init_lidar(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        lidar_pos = np.array([self.px, self.py, self.theta], dtype=np.float32)
        ranges = np.ones((self.n_angles,), dtype=np.float32) * (self.range_max + 1)
        angles = np.linspace(self.scan_min_angle,
                             self.scan_max_angle-self.scan_increment,
                             self.n_angles) + lidar_pos[2]
        
        return ranges, angles, lidar_pos

    def compute_scan(
        self,
        humans: Union[List[Human], List], 
        map_info: Union[MAPInfo, np.ndarray],
        get_static: bool = False,
        debug:bool = False,
        )-> Tuple[np.ndarray, np.ndarray, List[bool]]:

        ranges, angles, lidar_pos = self._get_init_lidar()
        which_visible = []
        if not debug:
            render_contours_in_lidar(ranges, angles, map_info.flat_contours, lidar_pos[:2])
            
            if get_static:
                static_ranges = deepcopy(ranges)
                static_angles = deepcopy(angles)
                static_mask = static_ranges != self.range_max
                static_masking = static_ranges[static_mask]
                static_ranges_range = len(static_masking)

                if self.add_scan_noise and static_ranges_range > 0: # do not add noise when we make collision threshold
                    static_ranges[static_mask] = static_masking + np.random.normal(
                        0, self.scan_noise_std, static_ranges_range
                    )

                # Store static scan results
                static_ranges = static_ranges
                static_angles = static_angles
            
            other_agents = []

            for human in humans:
                pos = np.array([human.px, human.py, human.theta], dtype=np.float32)
                dist = human.distances_travelled_in_base_frame.astype(np.float32)
                vel = np.array([human.vx, human.vy], dtype=np.float32)
                agent = CSimAgent(pos, dist, vel, type_="legs", radius = human.leg_size)
                other_agents.append(agent)

            # Render human agents into the lidar
            map_info.converter_cmap2d.render_agents_in_lidar(ranges, angles, other_agents, lidar_pos[:2])
            which_visible = [agent.get_agent_which_visible() for agent in other_agents]

            # Apply mask to the ranges
            mask = ranges != (self.range_max + 1)
            masking = ranges[mask]
            ranges_range = len(masking)

            # Optionally, add noise to the dynamic scan
            if self.add_scan_noise and ranges_range > 0: # do not add noise when we make collision threshold
                ranges[mask] = masking + np.random.normal(
                    0, self.scan_noise_std, ranges_range
                )

            # Clip the ranges to the maximum allowed value
            ranges[mask] = np.clip(ranges[mask], 0, self.range_max)


            self.scan = ranges if not get_static else static_ranges
            self.angles = angles if not get_static else static_angles
            ranges = ranges[::-1]
            angles = (angles - self.theta)
        else:
            obstacle_vertices = map_info
            render_contours_in_lidar(ranges, angles, obstacle_vertices, lidar_pos[:2])
        return ranges, angles, which_visible

    def _update_subgoal(self) -> None:
        position = np.array([self.px, self.py], dtype = np.float32)
        self.subgoal = self.pure_pursuit.find_subgoal(self.path, position)

    def transform_local_coordinate_path(self):
        # 캐싱된 theta 배열 재사용
        if self._cached_path_th is None or self._cached_path_th.shape[0] != self.path.shape[0]:
            self._cached_path_th = np.zeros((self.path.shape[0]), dtype=self.path.dtype)[:, None]
        
        path_xy = self.path  # deepcopy 제거
        path_in_world = np.concatenate((path_xy, self._cached_path_th), axis=1)
        path_in_baselink = apply_tf_to_poses(path_in_world, self.world_in_baselink)
        self.local_path = path_in_baselink[:, :2]  # deepcopy 제거
        self.local_sampled_path = get_sampled_path(self.local_path, 16)
        # print("path and local sampled path : ", self.local_sampled_path)
        
    def transform_local_coordinate_sampled_path(self):
        # 캐싱된 theta 배열 재사용
        if self._cached_sampled_path_th is None or self._cached_sampled_path_th.shape[0] != self.sampled_path.shape[0]:
            self._cached_sampled_path_th = np.zeros((self.sampled_path.shape[0]), dtype=self.sampled_path.dtype)[:, None]
        
        path_xy = self.sampled_path  # deepcopy 제거
        path_in_world = np.concatenate((path_xy, self._cached_sampled_path_th), axis=1)
        path_in_baselink = apply_tf_to_poses(path_in_world, self.world_in_baselink)
        self.local_sampled_path = path_in_baselink[:, :2]  # deepcopy 제거
        # print("sampled and local sampled path : ", self.sampled_path, self.local_sampled_path)
        
    def update_local_subgoal(self):
        self._update_subgoal()
        subgoal_xy = deepcopy(self.subgoal)  ## np.ndarray (2,)
        subgoal_in_world = np.array([*subgoal_xy,0.0])  ## np.ndarray (3,)
        subgoal_in_baselink = apply_tf_to_pose(subgoal_in_world, self.world_in_baselink)  ## np.ndarray (3,)
        self.local_subgoal = deepcopy(subgoal_in_baselink[:2])  ## np.ndarray (2,)
        
    def get_sampled_n_indexed_path(self, n: int):
        return get_n_closest_indexed_path(self.local_sampled_path, n)
        
