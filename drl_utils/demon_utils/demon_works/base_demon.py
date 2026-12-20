# from abc import abstractmethod
from omegaconf import OmegaConf
import os
import torch as th
import numpy as np
from stable_baselines3.common.utils import get_latest_run_id
from typing import Tuple 

class BaseDemon():
    def __init__(self, config: OmegaConf):
        self.config = config
        th.manual_seed(config.seed)
        if th.cuda.is_available():
            th.cuda.manual_seed_all(config.seed)
            th.cuda.manual_seed(config.seed)
        
        self.rng = np.random.default_rng(config.seed)
        folder_path = os.path.join(os.getcwd(), config.expert.folder)
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
        folder_path = os.path.join(os.getcwd(), config.expert.folder)
        latest_run_id = get_latest_run_id(folder_path, config.expert.file) 
        latest_run_id += 1
        self.transition_path = os.path.join(folder_path, config.expert.file+"_"+str(latest_run_id))
        self.name, self.ver = self.get_test_env_name(config)
    
    def get_demon_path(self):
        return self.transition_path

    def get_test_env_name(self, config: OmegaConf) -> Tuple[str, str]:
        split_name = config.env.env_name.split('-')
        name = split_name[0]
        ver = split_name[1]
        return name, ver