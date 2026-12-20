from crowd_sim.policy.robot_policy.base_policy import BasePolicy 
from crowd_sim.policy.robot_policy.encoder_policy import EncoderPolicy 
from crowd_sim.policy.robot_policy.datamap_policy import DataMapPolicy
from crowd_sim.policy.robot_policy.rlnav_policy import RLNavPolicy
from crowd_sim.policy.robot_policy.dwa_policy import DWAPolicy
from crowd_sim.policy.human_policy.linear import Linear
from crowd_sim.policy.human_policy.orca import ORCA
from crowd_sim.policy.human_policy.rl_collision_avoidance import RCA



def none_policy():
    return None

policy_factory = dict()
policy_factory['LINEAR'] = Linear
policy_factory['rca'] = RCA
policy_factory['orca'] = ORCA
policy_factory['base_policy'] = BasePolicy
policy_factory['encoder_policy'] = EncoderPolicy
policy_factory['dm_policy'] = DataMapPolicy
policy_factory['rlnav_policy'] = RLNavPolicy
policy_factory['dwa_policy'] = DWAPolicy
policy_factory['NONE'] = none_policy
