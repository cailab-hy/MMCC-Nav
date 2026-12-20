import numpy as np

from crowd_sim.policy.policy import Policy
from crowd_sim.utils.action import ActionRot
from omegaconf import OmegaConf

class DataMapPolicy(Policy):
    def __init__(self, config: OmegaConf):
        super().__init__(config)
        self.name = 'dm_policy'
        self.trainable = True
        self.multiagent_training = True
        self.kinematics = config.robot.kinematics
        self.v_pref = config.robot.v_pref
        self.time_step = config.env.time_step

    def __call__(self, raw_action):
        linvel = [0.3, 0.0, -0.15][raw_action[0]]
        angvel = [0.3, 0.0, -0.3][raw_action[1]]
        action = ActionRot(linvel, angvel)
        return action 


