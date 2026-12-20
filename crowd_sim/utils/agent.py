import numpy as np
from numpy.linalg import norm
import abc
from typing import Union
from crowd_sim.utils.action import ActionXY, ActionRot, ActionAccVel
from crowd_sim.utils.state import ObservableState, FullState, ObservableState_noV
from omegaconf import OmegaConf

from ccad_2d.pose2d import (
apply_tf_to_vel, 
inverse_pose2d, 
)

class Agent(object):
    def __init__(self, config:OmegaConf, section:str):
        """
        Base class for robot and human. Have the physical attributes of an agent.

        """
        subconfig = config.robot if section == 'robot' else config.human
        self.v_pref = subconfig.v_pref
        self.radius = subconfig.radius
        self.kinematics = subconfig.kinematics
        
        self.px = None
        self.py = None
        self.gx = None
        self.gy = None
        self.vx = None
        self.vy = None
        self.ax = None
        self.ay = None
        self.theta = None
        self.time_step = config.env.time_step
        self.prev_vel_x = self.vx
        self.prev_vel_y = self.vy
        self.prev_x = self.px
        self.prev_y = self.py
        self.prev_theta = self.theta
        
        self.baselink_in_world = None
        self.world_in_baselink = None
        self.vel_in_world = None
        self.vel_in_baselink = None 
        self.action = None

    def reset(self):
        """For state-full agents this function performs reseting at the beginning of each episode."""
        pass

    def set(self, px, py, gx, gy, vx, vy, theta, radius=None, v_pref=None):
        self.px = px
        self.py = py
        self.gx = gx
        self.gy = gy
        self.vx = vx
        self.vy = vy
        self.theta = theta
        self.prev_vel_x = self.vx
        self.prev_vel_y = self.vy
        self.prev_x = self.px
        self.prev_y = self.py
        self.baselink_in_world = np.array([self.px, self.py, self.theta])
        self.world_in_baselink = inverse_pose2d(self.baselink_in_world)
        self.vel_in_world = np.array([self.vx, self.vy, 0])  
        self.vel_in_baselink = apply_tf_to_vel(self.vel_in_world, self.world_in_baselink)

        if radius is not None:
            self.radius = radius
        if v_pref is not None:
            self.v_pref = v_pref

    def set_list(self, px, py, vx, vy, radius, gx, gy, v_pref, theta):
        self.px = px
        self.py = py
        self.gx = gx
        self.gy = gy
        self.vx = vx
        self.vy = vy
        self.theta = theta
        self.radius = radius
        self.v_pref = v_pref

    def get_observable_state(self):
        return ObservableState(self.px, self.py, self.vx, self.vy, self.radius)

    def get_observable_state_list(self):
        return [self.px, self.py, self.vx, self.vy, self.radius]

    def get_observable_state_noV(self):
        return ObservableState_noV(self.px, self.py, self.radius)

    def get_observable_state_list_noV(self):
        return [self.px, self.py, self.theta]

    def get_special_state_list(self):
        if self.kinematics == 'holonomic':
            return [self.px, self.py, self.gx, self.gy, self.vx, self.vy , self.theta, self.radius]

        else:
            return [self.px, self.py, self.gx, self.gy, self.vx, self.vy , self.theta, self.radius]
            
    def get_next_observable_state(self, action):
        self.check_validity(action)
        pos = self.compute_position(action, self.time_step)
        next_px, next_py = pos
        if self.kinematics == 'holonomic':
            next_vx = action.vx
            next_vy = action.vy
        else:
            next_theta = self.theta + action.r
            next_vx = action.v * np.cos(next_theta)
            next_vy = action.v * np.sin(next_theta)
        return ObservableState(next_px, next_py, next_vx, next_vy, self.radius)

    def get_full_state(self):
        return FullState(self.px, self.py, self.vx, self.vy, self.radius, self.gx, self.gy, self.v_pref, self.theta)

    def get_full_state_list(self):
        return [self.px, self.py, self.vx, self.vy, self.radius, self.gx, self.gy, self.v_pref, self.theta]

    def get_full_state_list_noV(self):
        return [self.px, self.py, self.radius, self.gx, self.gy, self.v_pref, self.theta]
        # return [self.px, self.py, self.radius, self.gx, self.gy, self.v_pref]

    def get_traj_state_list(self):
        return [self.px, self.py, self.theta ,self.vx, self.vy]
        #[x(m)0, y(m)1, theta(rad)2, v(m/s)3, omega(rad/s)4]

    def get_position(self):
        return self.px, self.py

    def set_position(self, position):
        self.px = position[0]
        self.py = position[1]

    def get_goal_position(self):
        return self.gx, self.gy

    def get_velocity(self):
        return self.vx, self.vy

    def get_start_position(self):
        return self.px, self.py

    def set_velocity(self, velocity):
        self.vx = velocity[0]
        self.vy = velocity[1]

    @abc.abstractmethod
    def act(self, ob):
        """
        Compute state using received observation and pass it to policy

        """

    def check_validity(self, action):
        if self.kinematics == 'unicycle':
            assert isinstance(action, (ActionRot, ActionAccVel))
            
        elif self.kinematics == 'holonomic':
            assert isinstance(action, ActionXY)


    def compute_velocity(self, action):
        if self.kinematics == 'holonomic':
            vx = action.vx
            vy = action.vy
        else:
            if isinstance(action, ActionRot):
                vx = action.v * np.cos(self.theta)
                vy = action.v * np.sin(self.theta)
        return vx, vy
    
    def compute_position(self, action):
        self.check_validity(action)
        if self.kinematics == 'holonomic':
            px = self.px + action.vx * self.time_step
            py = self.py + action.vy * self.time_step

        else: # unicycle
            if isinstance(action, ActionRot):
                theta = self.theta + action.r * self.time_step
                py = self.py + np.sin(theta) * action.v * self.time_step
                px = self.px + np.cos(theta) * action.v * self.time_step
                self.theta = (self.theta + action.r * self.time_step) % (2 * np.pi)
        return px, py

    def step(self, action):
        """
        Perform an action and update the state
        """
        self.check_validity(action)
        self.prev_vel_x = self.vx
        self.prev_vel_y = self.vy
        self.prev_x = self.px
        self.prev_y = self.py
        self.prev_theta = self.theta

        vel = self.compute_velocity(action)
        pos = self.compute_position(action)
        self.px, self.py = pos
        self.vx, self.vy = vel

        self.baselink_in_world = np.array([self.px, self.py, self.theta])
        self.world_in_baselink = inverse_pose2d(self.baselink_in_world)
        self.vel_in_world = np.array([self.vx, self.vy, (self.theta - self.prev_theta)/ self.time_step])  
        self.vel_in_baselink = apply_tf_to_vel(self.vel_in_world, self.world_in_baselink)

        self.action = action

    def reached_destination(self):
        return norm(np.array(self.get_position()) - np.array(self.get_goal_position())) < self.radius

