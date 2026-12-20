import numpy as np
import socialforce
from crowd_sim.policy.policy import Policy
from crowd_sim.utils.action import ActionXY


class SOCIAL_FORCE(Policy):
    def __init__(self, config):
        super().__init__(config)
        self.name = 'social_force'

    def predict(self, state):
        """
        : version => DSRNN
        :param state:
        :return:
        """
        # Pull force to goal
        delta_x = state.robot_state.gx - state.robot_state.px
        delta_y = state.robot_state.gy - state.robot_state.py
        dist_to_goal = np.sqrt(delta_x**2 + delta_y**2)
        if dist_to_goal == 0.0:
            return ActionXY(0, 0)
        desired_vx = (delta_x / dist_to_goal) * state.robot_state.v_pref
        desired_vy = (delta_y / dist_to_goal) * state.robot_state.v_pref
        KI = self.config.sf.KI # Inverse of relocation time K_i
        curr_delta_vx = KI * (desired_vx - state.robot_state.vx)
        curr_delta_vy = KI * (desired_vy - state.robot_state.vy)
        
        # Push force(s) from other agents
        A = self.config.sf.A # Other observations' interaction strength: 1.5
        B = self.config.sf.B # Other observations' interaction range: 1.0
        interaction_vx = 0
        interaction_vy = 0
        for other_human_state in state.human_states:
            delta_x = state.robot_state.px - other_human_state.px
            delta_y = state.robot_state.py - other_human_state.py
            dist_to_human = np.sqrt(delta_x**2 + delta_y**2)
            interaction_vx += A * np.exp((state.robot_state.radius + other_human_state.radius - dist_to_human) / B) * (delta_x / dist_to_human)
            interaction_vy += A * np.exp((state.robot_state.radius + other_human_state.radius - dist_to_human) / B) * (delta_y / dist_to_human)

        # Sum of push & pull forces
        total_delta_vx = (curr_delta_vx + interaction_vx) * self.config.sim.time_step
        total_delta_vy = (curr_delta_vy + interaction_vy) * self.config.sim.time_step

        # clip the speed so that sqrt(vx^2 + vy^2) <= v_pref
        new_vx = state.robot_state.vx + total_delta_vx
        new_vy = state.robot_state.vy + total_delta_vy
        act_norm = np.linalg.norm([new_vx, new_vy])

        if act_norm > state.robot_state.v_pref:
            return ActionXY(new_vx / act_norm * state.robot_state.v_pref, new_vy / act_norm * state.robot_state.v_pref)
        elif act_norm == 0:
            return ActionXY(0, 0)
        else:
            return ActionXY(new_vx, new_vy)
