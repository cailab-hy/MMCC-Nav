from crowd_sim.envs.rlnav_origin_sim import RLNavOriginSim
from crowd_sim.policy.robot_policy.dwa_policy import DWAPolicy


class DWASim(RLNavOriginSim):
    """RLNav-compatible environment driven by the classical DWA planner."""

    def step(self, action=None, update=False):
        policy = self.robot.policy
        if not isinstance(policy, DWAPolicy):
            raise TypeError("DWASim requires robot.policy_name=dwa_policy")

        dwa_action = policy.predict(self.robot, self.humans, self.map_info)
        return super().step(dwa_action, update=update)
