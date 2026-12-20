from drl_utils.env_utils.make_env import make_vec_env
from drl_utils.demon_utils.expert_policies import ORCAExertPolicy
from drl_utils.demon_utils.data.rollout import make_demons, save_demons
from drl_utils.demon_utils.demon_works.base_demon import BaseDemon

from imitation.data.wrappers import RolloutInfoWrapper
from imitation.data import rollout  
from omegaconf import OmegaConf

class ORCADemon(BaseDemon):
    def __init__(self, config: OmegaConf):
        super().__init__(config)
        ## make vec env
        vecenv = make_vec_env(env_name=config.env.env_name,
                     n_envs = config.default.num_processes,
                     rng = self.rng,
                     parallel = True, 
                     max_episode_steps = int(config.env.time_limit/ config.env.time_limit),
                     config = config,
                     phase= 'train',
                     post_wrappers=[lambda env, _: RolloutInfoWrapper(env)]
                     )
        ## create folder & init path
        expert = ORCAExertPolicy(vecenv)
        trajectories = make_demons(
            expert,
            vecenv,
            rollout.make_sample_until(min_timesteps=None, min_episodes= config.expert.save.min_episodes),
            rng=self.rng,
            from_human = False
        )
        save_demons(self.transition_path, trajectories)
