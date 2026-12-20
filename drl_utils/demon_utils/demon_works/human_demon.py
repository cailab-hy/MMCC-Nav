from drl_utils.env_utils.make_env import make_vec_env
from drl_utils.demon_utils.expert_policies import HumanPolicy
from drl_utils.demon_utils.data.rollout import make_demons, save_demons
from drl_utils.demon_utils.demon_works.base_demon import BaseDemon
from drl_utils.demon_utils.episode_server import DemonServer

from imitation.data.wrappers import RolloutInfoWrapper
from imitation.data import rollout  
from omegaconf import OmegaConf
import subprocess 
import rospy
import time

class HumanDemon(BaseDemon):
    def __init__(self, config: OmegaConf, env_make_kwargs):        
        super().__init__(config)
        self.env_make_kwargs = env_make_kwargs

    def run(self):
        vecenv = make_vec_env(env_name=f'{self.name}-{self.ver}' ,
                     n_envs = 1,
                     rng = self.rng,
                     parallel = False, 
                     max_episode_steps = int(self.config.env.time_limit/ self.config.env.time_step),
                     phase='train',
                     config = self.config,
                     post_wrappers=[lambda env, _: RolloutInfoWrapper(env)],
                     env_make_kwargs = self.env_make_kwargs
                     )
        subprocess.call([f'gnome-terminal --command "roslaunch joy ps4joy.launch"'], shell=True)
        time.sleep(1)
        self._set_param(self.config) 

        subprocess.call([f'gnome-terminal --command "rostopic echo /joy_orig"'], shell=True)
        time.sleep(1)

        subprocess.call([f'gnome-terminal --command "python3 -m drl_utils.demon_utils.joystic_controller"'], shell=True)
        time.sleep(1)

        subprocess.call([f'gnome-terminal --command "rostopic echo expert_cmd_vel"'], shell=True)
        
        expert = HumanPolicy(vecenv)
        trajectories = make_demons(
            expert,
            vecenv,
            rollout.make_sample_until(min_timesteps=None, min_episodes = self.config.expert.min_episodes),
            accept_False_Done=False,
            rng=self.rng,
            from_human = True,
            epi_done_server= DemonServer(self.config),
        )
        save_demons(self.transition_path, trajectories)

        ## killing all of ros
        subprocess.call([f'gnome-terminal --command "rosnode kill -a"'], shell=True)
        vecenv.close()
        del vecenv, trajectories, expert

    def _set_param(self, config: OmegaConf):
        rospy.set_param('max_lin_vel',config.expert.expert.max_lin_vel)
        rospy.set_param('max_ang_vel',config.expert.expert.max_ang_vel)
        rospy.set_param('min_lin_vel',config.expert.expert.min_lin_vel)
        rospy.set_param('min_ang_vel',config.expert.expert.min_ang_vel)
        rospy.set_param('max_lin_acc',config.expert.expert.max_lin_acc)
        rospy.set_param('max_ang_acc',config.expert.expert.max_ang_acc)
        rospy.set_param('time_step_',config.env.time_step)

        # rospy.set_param('lin_control_sensitive', config.expert.expert.lin_control_sensitive)
        # rospy.set_param('ang_control_sensitive', config.expert.expert.ang_control_sensitive)
