from typing import Union, Dict 
from imitation.policies.base import NonTrainablePolicy
from stable_baselines3.common.vec_env import VecNormalize
import numpy as np
import rospy
from geometry_msgs.msg import TwistStamped
import torch as th 
from crowd_sim.utils.action import ActionRot, ActionXY
from crowd_sim.utils.robot import Robot

class ORCAExertPolicy(NonTrainablePolicy):
    def __init__(self, venv: VecNormalize):

        super().__init__(
            observation_space=venv.observation_space,
            action_space=venv.action_space,
        )
        self.venv = venv

    def _choose_action(
        self,
        obs: Union[np.ndarray, Dict[str, np.ndarray]],
    ):
        pass     
    
    def _predict(
        self,
        obs: Union[th.Tensor, Dict[str, th.Tensor]],
        deterministic: bool = False,
    ):
        np_actions = obs['robotstate_obs'][:,2:4] 
        th_actions = th.as_tensor(np_actions, device='cpu') 
        return th_actions

    def forward(self, *args):
        raise NotImplementedError 
    

class HumanPolicy(NonTrainablePolicy):
    use_sde = False
    def __init__(self, venv: VecNormalize):
        super().__init__(
            observation_space=venv.observation_space,
            action_space=venv.action_space,
        )
        rospy.init_node('expert_policy')
        
        self.sub_cmd = rospy.Subscriber('/expert_cmd_vel', TwistStamped, self._subscribe_joystic)
        self.expert_action = np.zeros((2,))

    def _choose_action(
        self,
        obs: Union[np.ndarray, Dict[str, np.ndarray]],
    ) -> np.ndarray:
        pass
    
    def _predict(
        self,
        obs: Union[th.Tensor, Dict[str, th.Tensor]],
        deterministic: bool = False,
    ):  
        th_actions = th.as_tensor(self.expert_action, device='cpu')
        
        return th_actions


    def _subscribe_joystic(self, msg: TwistStamped):
        angular = msg.twist.angular.z
        linear = msg.twist.linear.x
        self.expert_action = np.array([linear, angular])

    def forward(self, *args):
        raise NotImplementedError 
    