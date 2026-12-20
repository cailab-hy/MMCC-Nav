import numpy as np
from crowd_sim.policy.policy import Policy
from crowd_sim.utils.action import ActionXY


class Linear(Policy):
    def __init__(self,config):
        super().__init__()
        self.trainable = False
        self.kinematics = 'holonomic'
        self.multiagent_training = True
        
    def predict(self, state):
        self_state = state.robot_state
        theta = np.arctan2(self_state.gy-self_state.py, self_state.gx-self_state.px)
        vx = np.cos(theta) * self_state.v_pref
        vy = np.sin(theta) * self_state.v_pref
        action = ActionXY(vx, vy)
        return action
