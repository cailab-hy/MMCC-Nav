import numpy as np
import gymnasium as gym 
from gymnasium import spaces
from crowd_sim.env_manager.obstacle_manager import ObstacleManager 
from crowd_sim.env_manager.visualize_manager import VisualizeManager
from crowd_sim.env_manager.base_managers.observation_manager import ObservationManager 
from crowd_sim.env_manager.base_managers.reward_manager import RewardManager 
from crowd_sim.env_manager.map_manager import MapManager
from crowd_sim.utils.robot import Robot
from crowd_sim.utils.human import Human
import random
from omegaconf import OmegaConf

class BaseSim(gym.Env):
    metadata = {'render_modes':["human", "rgb_array"],
                "render_fps": 50,}
    render_mode = 'human'

    def __init__(
        self, 
        stack_scan_num: int,
        map_size: int, 
        max_lin_vel: float,
        max_ang_vel: float
        ):
        super(BaseSim,self).__init__()
        self.thisSeed = None 
        self.nenv = None 
        self.phase = None   
        self.test_case = None
        self.time_limit = None
        d = {}
        d['occ'] = spaces.Box(low=-np.inf, high=np.inf, shape=(stack_scan_num, map_size, map_size), dtype = np.float64)  
        d['robot_tf'] = spaces.Box(low=-np.inf, high=np.inf, shape=(stack_scan_num, 6), dtype = np.float64)  
        self.observation_space = spaces.Dict(d)
        action_space = np.array([max_lin_vel, max_ang_vel])
        self.action_space = spaces.Box(low=-action_space, high=action_space, shape = (2,), dtype = np.float64)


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
        ## default manager
        self.MapManager = MapManager(config, phase)
        self.VisManager = VisualizeManager(config)
        self.ObManager = ObstacleManager(config)

    def set_robot(self, config: OmegaConf):
        self.robot = Robot(config, 'robot')
        self.humans = [Human(config, id = i+1) for i in range(config.env.human_num)]

    def set_manager(self, config):
        self.Observation = ObservationManager(config)
        self.Reward = RewardManager(config)

    def set_default_param(self, phase, test_case, seed):
        if self.phase is not None:
            phase = self.phase
        if self.test_case is not None:
            test_case=self.test_case

        if self.robot is None:
            raise AttributeError('robot has to be set!')
        assert phase in ['train', 'val', 'test', 'fixed_scene']
        if test_case is not None:
            self.case_counter[phase] = test_case # test case is passed in to calculate specific seed to generate case

        counter_offset = {'train': self.case_capacity['val'] + self.case_capacity['test'],
                          'val': 0, 
                          'test': self.case_capacity['val'],
                          'fixed_scene': 0}
        if self.thisSeed is None:
            self.thisSeed = seed 

        seed = counter_offset[phase] + self.case_counter[phase] + self.thisSeed
        random.seed(seed)
        np.random.seed(seed)
        self.rng = np.random.default_rng(seed)
        self.case_counter[phase] = (self.case_counter[phase] + int(1*self.nenv)) % self.case_size[phase]

     
    def reset(self, phase='train', test_case=None, seed = 0, options = None):
        self.set_default_param(phase, test_case, seed)
        self.map_info = self.MapManager.generate_map(self.rng)
        self.robot, self.humans = self.ObManager.generate_agents(self.robot, 
                                                                 self.humans,
                                                                 self.map_info, 
                                                                 self.rng
                                                                 ) # generate_agents needs so much computation 
        
        
        self.Reward.reward_reset(self.robot)
        obs_dict, self.which_visible = self.Observation(robot = self.robot,
                                    humans = self.humans, 
                                    map_info = self.map_info,
                                    is_reset=True)
        return obs_dict, {} 
    
     
    def step(self, action, update = False):
        self.robot.current_time += self.time_step
        reward, done, episode_info = self.Reward.step_reward(self.robot, approach=False)
        info =  {'info': episode_info, 'map_name': self.map_info.name} 
        self.robot, self.humans = self.ObManager.step_agents(self.robot, 
                                                             action,
                                                             self.humans, 
                                                             self.map_info,
                                                             self.rng)
        
        obs_dict, self.which_visible = self.Observation(robot = self.robot, 
                                    humans=self.humans, 
                                    map_info= self.map_info)
        
        return obs_dict, reward, done, False, info
    
    def render(self):
        self.VisManager.render(self.robot, self.map_info, self.humans, self.which_visible, self.phase)
                                
 
