import numpy as np

from crowd_sim.policy.policy import Policy
from crowd_sim.utils.action import ActionRot
from omegaconf import OmegaConf

class RLNavPolicy(Policy):
    def __init__(self, config: OmegaConf):
        super().__init__(config)
        self.name = 'rlnav_policy'
        self.trainable = True
        self.multiagent_training = True
        self.kinematics = config.robot.kinematics
        self.v_pref = config.robot.v_pref
        self.time_step = config.env.time_step

    def __call__(self, raw_action):
        # action = None
        # ##   linvel   angvel
        # ## 0   +        +
        # ## 1   +        .
        # ## 2   +        -
        # ## 3   .        +
        # ## 4   .        .
        # ## 5   .        -
        # ## 6   -        +
        # ## 7   -        .
        # ## 8   -        -
        # angvel = 0.0
        # linvel = 0.0
        # if raw_action % 3 == 0:  
        #     angvel = -0.3
        # elif raw_action % 3 == 1:
        #     pass
        # else:
        #     angvel = 0.3
        # if raw_action // 3 == 0:
        #     linvel = 0.3
        # elif raw_action // 3 == 1:
        #     pass
        # else:
        #     linvel = -0.15
        # action = ActionRot(linvel, angvel)

        linvel = [0.3, 0.0, -0.15][raw_action[0]]
        angvel = [0.3, 0.0, -0.3][raw_action[1]]
        action = ActionRot(linvel, angvel)
        return action 


