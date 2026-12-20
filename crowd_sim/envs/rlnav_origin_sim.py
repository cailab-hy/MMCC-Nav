import numpy as np
import time
from gymnasium import spaces
from omegaconf import OmegaConf
from copy import deepcopy
from crowd_sim.envs.base_sim import BaseSim
from crowd_sim.env_manager.compar_algo_managers.observations.rlnav_origin_observation import RLNavOriginObservation
from crowd_sim.env_manager.compar_algo_managers.rewards.rlnav_origin_reward import RLNavOriginRewardManager
from crowd_sim.env_manager.map_manager import MapManager
from crowd_sim.env_manager.obstacle_manager import ObstacleManager 
from crowd_sim.env_manager.visualize_manager import VisualizeManager
from crowd_sim.env_manager.rendering_manager import SimpleImageViewer
from crowd_sim.utils.human import Human

class RLNavOriginSim(BaseSim):
    metadata = {'render_modes':["human", "rgb_array"],
                "render_fps": 50}
    render_mode = 'human'
    count_step = 0
    n_env_count = []
    init_time = time.time()
    def __init__(
        self,
        phase: str,
        map_size: int, 
        num_channels: int
        ):
        super(BaseSim,self).__init__()
        self.thisSeed = None 
        self.nenv = None 
        self.ns = len(self.n_env_count)
        self.n_env_count.append(0)
        self.phase = None   
        self.test_case = None
        self.time_limit = None
        self.phase = phase
        self.map_size = map_size
        self.occ_shape = (num_channels, self.map_size, self.map_size)
        self.occ = np.zeros(self.occ_shape, dtype=np.float32)
        self.ct = time.time()
        
        d = {}
        d['costmap'] = spaces.Box(
            low=0, 
            high=255, 
            shape=self.occ_shape, 
            dtype=np.float32
        )
        d['rlnav_infos'] = spaces.Box(
            low=-np.inf, 
            high=np.inf, 
            shape=(2+2,), ## goal(2), velocity(2)
            dtype=np.float32
        )
        self.observation_space = spaces.Dict(d)
        self.obs = {
            'costmap': np.zeros(self.occ_shape, dtype=np.float32),
            'rlnav_infos': np.zeros(4, dtype=np.float32)
        }
        
        self.action_space = spaces.Discrete(9)
        self.ep_reward = 0.0
        
    def configure(
        self, 
        config: OmegaConf, 
        nenv:int, 
        phase:str, 
        )->None:

        self.nenv = nenv
        self.phase = phase 
        self.time_limit = config.env.time_limit
        self.time_step = config.env.time_step
        self.human_num = config.env.human_num
        self.case_capacity = {'train': np.iinfo(np.uint32).max - 2000, 'val': 1000, 'test': 1000, 'fixed_scene': 1000}
        self.case_size = {'train': np.iinfo(np.uint32).max - 2000, 'val': config.env.val_size,
                            'test': config.env.test_size, 'fixed_scene': 1000}
        self.case_counter = {'train': 0, 'test': 0, 'val': 0, 'fixed_scene': 0}
        self.robot_actions = []

        self.set_robot(config)
        self.set_manager(config)

    def set_humans(self, config: OmegaConf):
        self.ObManager.resize_human_agents(config.env.human_num)
        self.humans = [Human(config, id = i+1) for i in range(config.env.human_num)]

    def set_goal_distance(self, config: OmegaConf):
        self.ObManager.reconfig_goal_distances(config.robot.min_goal_dist, config.robot.max_goal_dist)

    def set_manager(self, config):
        ## default manager
        self.MapManager = MapManager(config, self.phase)
        self.VisManager = VisualizeManager(config)
        self.ObManager = ObstacleManager(config)
        self.Observation = RLNavOriginObservation(config)
        self.Reward = RLNavOriginRewardManager(config)
        self.ImageViewer = SimpleImageViewer()

    def render(self):
        self.VisManager.render(self.robot, self.map_info, self.humans, self.which_visible, self.phase)
        occ = deepcopy(self.occ)
        occ = occ * 255
        occ = (np.sum(np.flip(occ, axis=(1,2)), axis=0)).astype(np.uint8) # 5,60,60->60,60
        occ = np.stack([occ]*3,axis =-1) # 60,60->60,60,3
        self.ImageViewer.imshow(occ)

    def reset(self, phase='train', test_case=None, seed = 0, options = None, map_name = None):
        self.set_default_param(phase, test_case, seed)
        if self.phase == 'fixed_scene':
            self.map_info = self.MapManager.generate_map()
        else:
            self.map_info = self.MapManager.generate_map(self.rng)
        use_fixed_start_goal = True if self.phase in ['val', 'fixed_scene'] else False
        self.robot, self.humans = self.ObManager.generate_agents(
            self.robot, 
            self.humans,
            self.map_info, 
            self.rng,
            ns=self.ns,
            use_fixed_start_goal=use_fixed_start_goal,
        ) # generate_agents needs so much computation 

        
        self.Reward.reward_reset()
        self.ep_reward = 0.0
        obs, self.which_visible = self.Observation(
            robot = self.robot,
            humans = self.humans, 
            map_info = self.map_info,
            is_train = self.phase == 'train',
            is_reset=True
        )
        # print(f"[{self.count_step}] rlnav infos in reset function : {obs['rlnav_infos']}")
        self.obs = obs
        return obs, {} 
    
    def step(self, action, update = False):
        self.count_step += 1
        self.robot.current_time += self.time_step

        ## calculate reward from current state
        reward, done, episode_info = self.Reward.step_reward(self.obs, self.robot, approach=False)
        info =  {'info': episode_info, 'map_name': self.map_info.name} 
        
        ## update agent
        self.robot, self.humans = self.ObManager.step_agents(
            self.robot, action, self.humans, self.map_info, self.rng
        )
        
        ## update next state
        next_state, self.which_visible = self.Observation(
            robot = self.robot, 
            humans=self.humans, 
            map_info= self.map_info,
            is_train = self.phase == 'train',
        )
        self.occ = next_state['costmap'].copy()
        self.obs = next_state
        self.ep_reward += reward
        # if self.ns == 1:
        #     self.render()
        return next_state, reward, done, False, info
    
