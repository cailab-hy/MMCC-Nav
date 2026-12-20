from omegaconf import OmegaConf
from crowd_sim.utils.human import Human
from crowd_sim.utils.robot import Robot
from crowd_sim.utils.utils import (
    observation_to_dict, 
    batch_ij_to_xy,
    ij_to_xy,
    MAPInfo,
    MapPoint
)
import numpy as np
import torch as th 
from typing import List, Tuple, Union
from crowd_sim.policy.policy_factory import policy_factory
import crowd_sim, os
from copy import copy, deepcopy
import datamap2d
import torch.nn as nn
from crowd_sim.policy.policy import Policy
from crowd_sim.policy.human_policy.orca import ORCA
from scipy.interpolate import splprep, splev

def smooth_path(path):
    if len(path) < 3:
        k = 1
    else:
        k = 3  
    try:
        tck, u = splprep([path[:, 0], path[:, 1]], s=3, k=k)
        unew = np.linspace(0, 1, 100)
        out = splev(unew, tck)
        return np.vstack(out).T
    except TypeError as e:
        return path 

class ObstacleManager():
    """
    Generate agents and step agents (With humans and robot)
    """

    def __init__(self, config: OmegaConf):
        self.config = config
        self.random_attributes = config.env.randomize_attributes
        self.freq_update_goal = config.human.freq_update_goal
        self.prob_update_goal = config.human.prob_update_goal
        self.min_goal_dist = config.robot.min_goal_dist
        self.max_goal_dist = config.robot.max_goal_dist
        self.goal_far_from_robot_path = config.human.goal_far_from_robot_path
        self.start_far_from_robot_init = config.human.start_far_from_robot_init
        self.human_num = config.env.human_num
        self.human_policy_name = config.human.policy_name
        if self.human_num>0:
            self.human_policy :Union[nn.Module, Policy] = policy_factory[config.human.policy_name](config)
            if isinstance(self.human_policy, nn.Module):
                self.human_policy.load_state_dict(
                    th.load(
                        os.path.join(
                            os.path.dirname(crowd_sim.__file__), 'policy/human_policy/human_policy.pth')
                        , map_location=th.device('cpu')
                    )
                )
        else:
            self.human_policy = None        
        self.map_point = None
        self.action_bound = [[0, -1], [1, 1]]

    def _checking_collision(self, robot:Robot, flat_contours:np.ndarray, safety_dist: float):
        collision = False 
        ranges, _, _= robot.compute_scan([], flat_contours, debug = True)
        if np.min(ranges) <= robot.radius + safety_dist:
            collision = True 
        return collision

    def generate_agents(
        self, 
        robot: Robot, 
        humans: List[Human],
        map_info: MAPInfo,
        rng: np.random.Generator,
        ns: str="",
        use_fixed_start_goal: bool = False,
        ) -> Tuple[Robot, List[Human]]:
        robot = self._generate_robot(robot, map_info, rng, ns)
        if self.human_num>0 and not use_fixed_start_goal:
            humans = self._generate_humans(robot, humans, map_info, rng)
            humans = self._sort_humans(robot, humans)
        elif self.human_num>0 and map_info.name == "empty":
            humans = self._generate_humans_with_fixed_start_goal(robot, humans, map_info, rng)
            humans = self._sort_humans(robot, humans)
        elif self.human_num>0 and map_info.name == "cross":
            humans = self._generate_humans_with_fixed_start_goal(robot, humans, map_info, rng, center=True)
            humans = self._sort_humans(robot, humans)
        elif self.human_num>0 and map_info.name == "line":
            humans = self._generate_human_across_the_robot(robot, humans, map_info, rng)
            humans = self._sort_humans(robot, humans)
        elif self.human_num>0 and map_info.name == "counter":
            humans = self._generate_human_across_the_robot(robot, humans, map_info, rng)
            humans = self._sort_humans(robot, humans)
        elif self.human_num>0 and map_info.name == "right":
            humans = self._generate_humans_with_fixed_start_goal(robot, humans, map_info, rng, side='right')
            humans = self._sort_humans(robot, humans)
        elif self.human_num>0 and map_info.name == "left":
            humans = self._generate_humans_with_fixed_start_goal(robot, humans, map_info, rng, side='left')
            humans = self._sort_humans(robot, humans)
        elif self.human_num>0 and map_info.name == "mixed":
            humans = self._generate_humans_with_fixed_start_goal(robot, humans, map_info, rng, side='mixed')
            humans = self._sort_humans(robot, humans)
        return robot, humans 

    def reconfig_goal_distances(
        self,
        min_goal_dist,
        max_goal_dist
        ) -> None:
        self.min_goal_dist = min_goal_dist
        self.max_goal_dist = max_goal_dist

    def resize_human_agents(
        self,
        human_num
        ) -> None:
        self.human_num = human_num
        if self.human_policy is None:
            self.human_policy :Union[nn.Module, Policy] = policy_factory[self.config.human.policy_name](self.config)
            if isinstance(self.human_policy, nn.Module):
                self.human_policy.load_state_dict(
                    th.load(
                        os.path.join(
                            os.path.dirname(crowd_sim.__file__), 'policy/human_policy/human_policy.pth')
                        , map_location=th.device('cpu')
                    )
                )
    
    def _sort_humans(
        self,
        robot: Robot,
        humans: List[Human]
        ):
        distances = []
        humans_np = np.array([[human.px, human.py] for human in humans])
        distances = np.linalg.norm(humans_np - np.array([robot.px, robot.py]), axis=1)
        descending_order = np.array(distances).argsort()
        humans = np.array(humans)[descending_order]
        humans = humans.tolist()
        return humans 

    def _generate_robot(
        self, 
        robot: Robot, 
        map_info: MAPInfo,
        rng:np.random.Generator,
        ns: str="",
        ):
        robot.scan_noise_std = rng.uniform(*robot.scan_noise_std_range) 
        start, goal, map_info = self._robot_sample_start_goal_path(map_info = map_info, 
                                                            min_goal_dist = self.min_goal_dist, 
                                                            max_goal_dist = self.max_goal_dist,
                                                            robot = robot,
                                                            rng = rng
                                                            ) # computation so much in here
        copy_cmap2d = copy(map_info.converter_cmap2d)
        copy_cmap2d.from_closed_obst_vertices(contours = map_info.obstacle_vertices,
                                        resolution = map_info.resolution,
                                        )
        copy_cmap2d = copy_cmap2d.as_coarse_map2d()
        extra_costs = 1./(0.01+copy_cmap2d.as_sdf())

        occupancy_map = copy_cmap2d.occupancy() 
        occupancy_map = np.rot90(occupancy_map)
        goal_ij = copy_cmap2d.xy_to_ij(np.array([goal], dtype=np.float32)
                                            , clip_if_outside= True)
        cost = copy_cmap2d.dijkstra(goal_ij[0], extra_costs=extra_costs, inv_value=-1, connectedness=4)
        start_ij = copy_cmap2d.xy_to_ij(np.array([start], dtype=np.float32)
                                            ,clip_if_outside= True)
        path, _ = datamap2d.path_from_dijkstra_field(cost, start_ij[0])
        path = copy_cmap2d.ij_to_xy(np.array(path))

        ## lastly checking dist lenght and divid path 
        diffs = np.diff(path, axis=0) 
        distances = np.sqrt(np.sum(diffs**2, axis=1))  
        total_length = np.sum(distances)
        if total_length > self.min_goal_dist and total_length< self.max_goal_dist:
            path = path 
        else:
            dist_sum = 0
            for idx , dist in enumerate(distances):
                dist_sum += dist 
                if dist_sum > self.min_goal_dist and dist_sum < self.max_goal_dist: 
                    path = path[:idx]
                    break 
                    
        path = smooth_path(path)
        robot_theta = rng.uniform(0, 2 * np.pi)
        robot.set(start[0], start[1], path[-1,0], path[-1,1], 0, 0, robot_theta)
        robot.set_path(path)
        robot.current_time = 0
        return robot 
    
    def _get_human_obs(
        self, 
        robot: Robot,
        humans: List[Human],
        map_info: MAPInfo,
        ):
        flat_contours = map_info.flat_contours
        for i, human in enumerate(humans):
            other_agents = [h for h in humans if h != human]
            if human.can_see_robot:
                other_agents += [robot]
            human_obs = human.convert_obs(other_agents, flat_contours)
            human_obs = human.stack_scan(human_obs)
            human.prev_humans_obs_queue.append(human_obs)
            
    def _generate_humans(
        self, 
        robot: Robot,
        humans: List[Human],
        map_info: MAPInfo,
        rng:np.random.Generator,
        ) -> List[Human]:
        robot_path = robot.path
        rs, cs = map_info.rs, map_info.cs
        able_ij = np.concatenate([rs[:,None], cs[:,None]], axis = -1)
        able_pose = batch_ij_to_xy(able_ij, map_info.resolution, map_info.origin)
        robot_position = np.array([robot.px, robot.py])

        diff = robot_position - able_pose
        dist = np.sqrt(np.sum(diff ** 2, axis=1))
        mask = dist > self.start_far_from_robot_init
        able_pose = able_pose[mask]
        able_ij = able_ij[mask]

        self.map_point = MapPoint(robot_path = robot.path, 
                 able_pose = able_pose,
                 able_ij = able_ij,
                 )
        points = rng.choice(len(robot_path), self.human_num)
        robot_path = robot_path[points]

        for idx, human in enumerate(humans):
            diff = able_pose - robot_path[idx]
            distance = np.sqrt(np.einsum('ij,ij->i', diff, diff))
            able_ij_ = able_ij[distance <= self.goal_far_from_robot_path]
            rs = able_ij_[:,0]
            cs = able_ij_[:,1]
            start, goal = self._human_sample_start_goal_path(
                rs,
                cs,
                map_info, 
                rng = rng,
            )
            human.set(start[0], start[1], goal[0], goal[1], 0, 0, 0)
            if self.random_attributes:
                human.sample_random_attributes()
        if self.human_policy_name == 'rca':
            self._get_human_obs(robot, humans, map_info)
        return humans 
    
    def _generate_humans_with_fixed_start_goal(
        self, 
        robot: Robot,
        humans: List[Human],
        map_info: MAPInfo,
        rng:np.random.Generator,
        center: bool = False,
        side: str = 'left',
    ) -> List[Human]:
        assert side in ['left', 'right', 'mixed']
        robot_start = np.array(robot.path[0])
        robot_goal = np.array(robot.path[-1])
        
        rs, cs = map_info.rs, map_info.cs
        able_ij = np.concatenate([rs[:,None], cs[:,None]], axis = -1)
        able_pose = batch_ij_to_xy(able_ij, map_info.resolution, map_info.origin)
        robot_position = np.array([robot.px, robot.py])

        diff = robot_position - able_pose
        dist = np.sqrt(np.sum(diff ** 2, axis=1))
        mask = dist > self.start_far_from_robot_init
        able_pose = able_pose[mask]
        able_ij = able_ij[mask]

        self.map_point = MapPoint(robot_path = robot.path, 
                 able_pose = able_pose,
                 able_ij = able_ij,
                 )
        d = robot_goal - robot_start
        d_norm = d / np.linalg.norm(d)
        left_vec = np.array([-d_norm[1], d_norm[0]])
        right_vec = -left_vec
        
        vec = [left_vec, right_vec]
        fixed_side = rng.choice([0,1])
        range_min, range_max = (0.45, 0.55) if center else (0.2, 0.8)
        for human in humans:
            if side == 'left':
                fixed_side = 0
            elif side == 'right':
                fixed_side = 1
            elif side == 'mixed':
                fixed_side = rng.choice([0,1])
            # 로봇 경로 상의 임의의 기준점 선택 (선형 보간)
            left_offset = rng.uniform(2.0, 5.0)
            right_offset = rng.uniform(2.0, 5.0)
            offset = [left_offset, right_offset]
            
            alpha = rng.uniform(range_min, range_max)
            base_point = (1 - alpha) * robot_start + alpha * robot_goal
            # human 시작점과 목표점 결정
            human_start = base_point + offset[fixed_side] * vec[fixed_side]
            human_goal = base_point + offset[1-fixed_side] * vec[1-fixed_side]
            human.set(human_start[0], human_start[1], human_goal[0], human_goal[1], 0, 0, 0)
            if self.random_attributes:
                human.sample_random_attributes()
        
        if self.human_policy_name == 'rca':
            self._get_human_obs(robot, humans, map_info)
        return humans 
    
    def _generate_human_across_the_robot(
        self, 
        robot: Robot,
        humans: List[Human],
        map_info: MAPInfo,
        rng:np.random.Generator,
    ) -> List[Human]:
        robot_start = np.array(robot.path[0])
        robot_goal = np.array(robot.path[-1])
        
        rs, cs = map_info.rs, map_info.cs
        able_ij = np.concatenate([rs[:,None], cs[:,None]], axis = -1)
        able_pose = batch_ij_to_xy(able_ij, map_info.resolution, map_info.origin)
        robot_position = np.array([robot.px, robot.py])

        diff = robot_position - able_pose
        dist = np.sqrt(np.sum(diff ** 2, axis=1))
        mask = dist > self.start_far_from_robot_init
        able_pose = able_pose[mask]
        able_ij = able_ij[mask]

        self.map_point = MapPoint(robot_path = robot.path, 
                 able_pose = able_pose,
                 able_ij = able_ij,
                 )
        d = robot_goal - robot_start
        # d_norm = d / np.linalg.norm(d)
        
        range_min, range_max = 0.7, 1.2
        for human in humans:
            alpha = rng.uniform(range_min, range_max)
            base_point = (1 - alpha) * robot_start + alpha * robot_goal
            # 로봇 경로 상의 임의의 기준점 선택 (선형 보간)
            rng_offset = np.array([rng.uniform(range_min, range_max), rng.uniform(range_min, range_max)])
            # human 시작점과 목표점 결정
            human_start = base_point + rng_offset
            human_goal = robot_start + rng_offset
            human.set(human_start[0], human_start[1], human_goal[0], human_goal[1], 0, 0, 0)
            if self.random_attributes:
                human.sample_random_attributes()
        
        if self.human_policy_name == 'rca':
            self._get_human_obs(robot, humans, map_info)
        return humans 
    
    def _human_sample_start_goal_path(
        self,
        rs: np.ndarray, 
        cs: np.ndarray,
        map_info:MAPInfo, 
        rng:np.random.Generator,
        start: Union[None, np.ndarray] = None,  
        ):
        fix_start = start is not None
        index = rng.choice(np.arange(len(rs)), size = 2)
        if not fix_start:
            start_idx = index[0]
            start_i, start_j = rs[start_idx], cs[start_idx]
            start = ij_to_xy([start_i, start_j], map_info)

        goal_idx = index[1]
        goal_i, goal_j = rs[goal_idx], cs[goal_idx]
        goal = ij_to_xy([goal_i, goal_j], map_info)
        return start, goal

    def _human_sample_start_goal_path_one_side(
        self,
        rs: np.ndarray, 
        cs: np.ndarray,
        map_info:MAPInfo, 
        rng:np.random.Generator,
        start: Union[None, np.ndarray] = None,  
        ):
        one_side = rng.choice([True, False])
        fix_start = start is not None
        index = rng.choice(np.arange(len(rs)), size = 2)
        if not fix_start:
            start_idx = index[0]
            start_i, start_j = rs[start_idx], cs[start_idx]
            start = ij_to_xy([start_i, start_j], map_info)

        goal_idx = index[1]
        goal_i, goal_j = rs[goal_idx], cs[goal_idx]
        goal = ij_to_xy([goal_i, goal_j], map_info)
        return start, goal
    
    def _robot_sample_start_goal_path(
        self, 
        map_info:MAPInfo, 
        min_goal_dist: float, 
        max_goal_dist: float,
        robot: Robot,
        rng:np.random.Generator
        ):
        rs, cs = deepcopy(map_info.rs), deepcopy(map_info.cs)
        flat_contours = deepcopy(map_info.flat_contours)
        num_try = 0 # debug
        
        # 문제가 발생할 수 있는 부분들:
        # 1. rs, cs가 비어있는 경우 - 맵 정보가 제대로 로드되지 않았을 때
        if len(rs) == 0 or len(cs) == 0:
            print("맵 좌표 정보가 비어있습니다")
            return None, None, map_info
            
        # 2. flat_contours가 비어있는 경우 - 장애물 정보가 없을 때  
        if len(flat_contours) == 0:
            print("장애물 정보가 비어있습니다")
            return None, None, map_info
            
        while True:
            num_try += 1
            if num_try % 10000 == 0:
                print("Failed to find a valid start position after 100 tries.")
                return None, None, map_info  # 실패 시 None 반환
                
            # 3. 인덱스 범위 체크 필요
            if len(rs) == 0:
                print("유효한 시작점을 찾을 수 없습니다")
                return None, None, map_info
                
            start_idx = rng.choice(np.arange(len(rs)))
            mask = np.ones(len(rs), dtype=bool)
            start_i, start_j = rs[start_idx], cs[start_idx]
            
            # 4. 맵 범위 체크 필요
            if not (0 <= start_i < map_info.height and 0 <= start_j < map_info.width):
                # print(f"시작점 ({start_i}, {start_j})이 맵 범위를 벗어났습니다")
                continue
                
            start = ij_to_xy([start_i, start_j], map_info)
            robot.px, robot.py = start[0] , start[1]
            
            # cost 맵에서 -1 값 확인
            # if map_info.cs[start_i, start_j] < 0:
            #     print(f"시작점 ({start_i}, {start_j})이 다닐 수 없는 영역입니다")
            #     continue
            collision = self._checking_collision(robot, 
                                                flat_contours,
                                                safety_dist=0.4
                                                )
            mask[start_idx] = False
            rs = rs[mask]
            cs = cs[mask]
            if not collision:
                # print("start position found, rs : ", rs, "cs : ", cs)
                break 
            
        ij_batch = np.concatenate([rs[:,None], cs[:, None]], axis = -1)
        xy_batch = batch_ij_to_xy(ij_batch,  map_info.resolution, map_info.origin)
        dist = np.linalg.norm((xy_batch - start), axis = -1)
        mask = (dist < max_goal_dist) & (dist > min_goal_dist)
        rs = rs[mask]
        cs = cs[mask]
        num_try = 0 # debug
        
        while True:
            num_try += 1
            if num_try % 10000 == 0:
                print("Failed to find a valid goal position after 100 tries.")
                return start, None, map_info  # 실패 시 None 반환
                
            # 5. 목표점도 동일한 체크 필요
            if len(rs) == 0:
                print("유효한 목표점을 찾을 수 없습니다") 
                return start, None, map_info
                
            goal_idx = rng.choice(np.arange(len(rs)))
            mask = np.ones(len(rs), dtype=bool)
            goal_i, goal_j = rs[goal_idx], cs[goal_idx]
            
            if not (0 <= goal_i < map_info.height and 0 <= goal_j < map_info.width):
                # print(f"목표점 ({goal_i}, {goal_j})이 맵 범위를 벗어났습니다")
                continue
                
            goal = ij_to_xy([goal_i, goal_j], map_info)
            robot.px, robot.py = goal[0] , goal[1]
            collision = self._checking_collision(robot, 
                                                 flat_contours,
                                                 safety_dist= 0.4
                                                 )
            mask[goal_idx] = False
            rs = rs[mask]
            cs = cs[mask]
            if not collision:
                # print("goal position found, rs : ", rs, "cs : ", cs)
                break
        dist = np.linalg.norm((np.array(start) - np.array(goal)))
        map_info._replace(rs=rs, cs=cs)
        return start, goal, map_info

    def _calculate_human_step(
        self, 
        robot:Robot,
        humans: List[Human],
        map_info: MAPInfo,
        rng:np.random.Generator
        )->List[Human]:
        if self.human_policy_name == 'rca':
            self._get_human_obs(robot, humans, map_info)
            scan_batch = np.zeros((self.human_num, 3, 512))
            goal_batch = np.zeros((self.human_num, 2))
            speed_batch = np.zeros((self.human_num, 2))

            for i, human in enumerate(humans):
                observation_dict = observation_to_dict(
                    human.prev_humans_obs_queue[-1]['observation'],
                    num_scan_stack=3, # human use 3 stack rule
                    n_angles=human.n_angles
                )
                scan_stack = observation_dict['scan_stack']
                # preprocess for pretrained human policy
                scan_stack = np.clip(scan_stack, 0., 6.)
                scan_stack = scan_stack / 6.0 - 0.5  
                px = human.px
                py = human.py
                theta = human.theta
                gx = human.gx 
                gy = human.gy
                # local goal (relative positions)
                cos = np.cos(theta)
                sin = np.sin(theta)
                dy = gy - py
                dx = gx - px
                local_x = dx * cos + dy * sin
                local_y = -dx * sin + dy * cos
                scan_batch[i, :, :] = scan_stack[-512:] # scan_stack.reshape(3, 512)
                goal_batch[i, :] = np.array([local_x, local_y])
                speed_batch[i, :] = np.array([human.prev_vel_x, human.prev_vel_y])

            scan_batch = th.from_numpy(scan_batch).float()
            goal_batch = th.from_numpy(goal_batch).float()
            speed_batch = th.from_numpy(speed_batch).float()

            mean = self.human_policy.get_actions(scan_batch, goal_batch, speed_batch)
            mean = mean.data.cpu().numpy()
            human_actions = np.clip(mean, a_min=self.action_bound[0], a_max=self.action_bound[1])

            for i, human in enumerate(humans):
                factor = human.v_pref / 1.0
                human_action = human_actions[i] * factor 
                human.uni_step(human_action[0], human_action[1])
        else:
            self.human_policy: ORCA
            for i, human in enumerate(humans):
                other_agents = [h.get_observable_state() for h in humans if h != human]
                if human.can_see_robot:
                    other_agents += [robot.get_observable_state()]
                human.holo_step(*self.human_policy.predict(human, other_agents))

        able_pose = self.map_point.able_pose
        able_ij = self.map_point.able_ij
        robot_path = self.map_point.robot_path
        points = rng.choice(len(robot_path), self.human_num)
        robot_path = robot_path[points]
        current_time = robot.current_time

        for idx, human in enumerate(humans):
            pose = np.array([human.px, human.py])
            goal = np.array([human.gx, human.gy])
            d = np.linalg.norm(pose - goal)
            if d < 0.25 or (current_time % self.freq_update_goal == 0 and rng.random() < self.prob_update_goal):

                diff = able_pose - robot_path[idx]
                distance = np.sqrt(np.einsum('ij,ij->i', diff, diff))
                able_ij_ = able_ij[distance <= self.goal_far_from_robot_path]
                rs = able_ij_[:,0]
                cs = able_ij_[:,1]
                _, goal = self._human_sample_start_goal_path(
                    rs,
                    cs,
                    map_info, 
                    start=pose,
                    rng=rng,
                )
                human.gx, human.gy = goal[0], goal[1] 

        return humans

    def step_agents(
        self, 
        robot: Robot, 
        action:np.ndarray,
        humans: List[Human],
        map_info: MAPInfo,
        rng:np.random.Generator
        ) -> Tuple[Robot, List[Human]]:
        if len(humans) > 0:
            humans = self._sort_humans(robot, humans)
            humans = self._calculate_human_step(robot ,humans, map_info, rng)
            for human in humans:
                human.update_dist_travelled()
        action = robot.policy(action)
        robot.step(action)

        return robot, humans 