from crowd_sim.utils.agent import Agent
from crowd_sim.utils.utils import (
observation_to_dict, 
angle_correction, 
transform_xys,
translation_matrix_from_xyz,
quaternion_matrix_from_yaw,
)
from omegaconf import OmegaConf
from crowd_sim.utils.action import ActionRot
import numpy as np 
from typing import Dict, Any
from collections import deque
from datamap2d import flatten_contours, render_contours_in_lidar
class Human(Agent):
    footprint = [
        [0.22, 0.19],
        [-0.22, 0.19],
        [-0.22, -0.19],
        [0.22, -0.19]
    ]

    angle_increment = 0.00613592315
    angle_min = -1.57079632679
    angle_max = 1.57079632679
    range_max = 6.
    n_angles = 512
    num_scan_stack = 3 

    def __init__(
        self, 
        config: OmegaConf,
        id: int, 
        section: str = 'humans'
        ):
        super().__init__(config, section)
        self.leg_size = config.human.leg.leg_size
        self.leg_max_size = config.human.leg.leg_max_size
        self.leg_min_size = config.human.leg.leg_min_size
        self.max_v_pref = config.human.vel.max_v_pref
        self.min_v_pref = config.human.vel.min_v_pref
        self.prob_can_see = config.human.prob_can_see
        self.prev_humans_obs_queue = deque(maxlen=2)
        self.distances_travelled_in_base_frame = np.zeros((3))
        ## for debug
        self.ranges = None
        self.angles = None
        self.can_see_robot = False
        self.id = id 

    def sample_random_attributes(self):
        self.v_pref = np.random.uniform(self.max_v_pref, self.min_v_pref)  
        self.leg_size = np.random.uniform(self.leg_min_size, self.leg_max_size)
        self.can_see_robot = np.random.random() < self.prob_can_see

    def uni_step(self, linvel, rotvel):
        self.prev_vel_x = self.vx
        self.prev_vel_y = self.vy
        self.prev_x = self.px
        self.prev_y = self.py
        self.vx = linvel * np.cos(self.theta)
        self.vy = linvel * np.sin(self.theta)
        # change pose here ....
        theta = self.theta + rotvel * self.time_step
        cos_theta, sin_theta = np.cos(theta), np.sin(theta)
        self.px += cos_theta * linvel * self.time_step
        self.py += sin_theta * linvel * self.time_step
        self.theta = theta % (2 * np.pi)

    def holo_step(self, vx, vy):
        self.px += vx * self.time_step
        self.py +=  vy * self.time_step
        self.vx = vx
        self.vy = vy

    def stack_scan(
        self, 
        obs: Dict[str, Any]
        ) -> Dict[str, Any]:
        scan = obs['observation'][:-7]
        other = obs['observation'][-7:]
        prev_scans = [scan] * (self.prev_humans_obs_queue.maxlen - len(self.prev_humans_obs_queue))

        for prev_obs in self.prev_humans_obs_queue:
            prev_scan = observation_to_dict(
                prev_obs['observation'],
                num_scan_stack=self.num_scan_stack,
                n_angles=self.n_angles
            )['scan']
            prev_scans.append(prev_scan)
        new_obs = obs.copy()
        new_obs['observation'] = np.concatenate(prev_scans + [
            scan, other
        ])
        return new_obs
    
    def update_dist_travelled(self):
        self.distances_travelled_in_base_frame[:] += self.vel_in_baselink * self.time_step

    def convert_obs(
        self, 
        other_agents, 
        flat_contours
    ):
        scan = self._compute_scan(other_agents, flat_contours)
        prev_pose = np.array([self.prev_x, self.prev_y])
        pose = np.array([self.px, self.py])
        vel = np.array([self.prev_vel_x, self.prev_vel_y])
        yaw = angle_correction(self.theta)
        observation = np.concatenate([scan, prev_pose, pose, vel, [yaw]])
        obs = {
            'observation': observation,
        }
        return obs
    
    def _compute_scan(
        self, 
        other_agents, 
        flat_contours
        ):
        lidar_pos = np.array([self.px, self.py, self.theta], dtype=np.float32)
        ranges = np.ones((self.n_angles,), dtype=np.float32) * self.range_max
        angles = np.linspace(self.angle_min,
                             self.angle_max - self.angle_increment,
                             self.n_angles) + lidar_pos[2]
        other_agents_contours = []
        for _, other_agent in enumerate(other_agents):
            footprint = other_agent.footprint
            transformed_footprint = transform_xys(
                translation_matrix_from_xyz(other_agent.px, other_agent.py, 0),
                quaternion_matrix_from_yaw(other_agent.theta),
                np.concatenate([footprint, [footprint[0]]]) 
            )
            transformed_footprint = [p.tolist() for p in transformed_footprint]
            other_agents_contours.append(transformed_footprint)
        if len(other_agents_contours) > 0:
            other_agents_contours = flatten_contours(other_agents_contours)
            flat_contours = np.concatenate([flat_contours, other_agents_contours])
        render_contours_in_lidar(ranges, angles, flat_contours, lidar_pos[:2]) 
        ranges = np.clip(ranges, 0, self.range_max)
        self.ranges = ranges
        self.angles = angles
        return ranges
