import numpy as np

from crowd_sim.policy.policy import Policy
from crowd_sim.utils.action import ActionRot, ActionXY
from omegaconf import OmegaConf

class BasePolicy(Policy):
	def __init__(self, config: OmegaConf):
		super().__init__(config)
		self.name = 'base_policy'
		self.trainable = True
		self.multiagent_training = True
		self.kinematics = config.robot.kinematics
		self.v_pref = config.robot.v_pref
		self.time_step = config.env.time_step

	def __call__(self, raw_action):
		action = ActionRot(raw_action[0], raw_action[1])
		return action 


