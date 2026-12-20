from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from gymnasium import spaces
import torch.nn as nn 
import torch as th 
import torch.nn.functional as F
from typing import Union, Dict
from stable_baselines3.common.type_aliases import TensorDict
from drl_utils.algorithms.extractors.coord_conv import CoordConv2d
import time

class MMVC(BaseFeaturesExtractor):
    def __init__(
        self, 
        observation_space,
        input_dim: int = 5,
        features_dim: int = 128
        ):
        super().__init__(observation_space, features_dim)

        input_dim = observation_space.shape[0]
        map_size = observation_space.shape[-1]
        
        self.dm_cnn_module = self.make_cnn_module(input_dim=input_dim, map_size=map_size)
        expected_input = th.zeros((1, *observation_space.shape))
        cnn_output_size = self.cal_cnn_output_size(expected_input)
        self.dm_linear_module = self.make_linear_module(cnn_output_size, features_dim)

    def make_cnn_module(self, input_dim:int, map_size :int = 60):
        cnn = []
        ## (w - f + 2p) / s + 1
        ## padding = "same" -> p = f // s
        cnn.extend([
            nn.Conv2d(in_channels=input_dim, out_channels=32, kernel_size=1, stride=1),  # (B,32,60,60)
            nn.ReLU(),
            
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, stride=1),  # (B,32,58,58)
            nn.BatchNorm2d(32),    # (B,32,58,58)
            nn.ReLU(),
                
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, stride=1),  # (B,32,56,56)
            nn.BatchNorm2d(32),    # (B,32,56,56)
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),  # (B,32,28,28)
            
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, stride=1),  # (B,32,26,26)
            nn.BatchNorm2d(32),    # (B,32,26,26)
            nn.ReLU(),
            
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, stride=1),  # (B,32,24,24)
            nn.BatchNorm2d(32),    # (B,32,24,24)
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),  # (B,32,12,12)
            
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, stride=1),  # (B,32,10,10)
            nn.BatchNorm2d(32),    # (B,32,10,10)
            nn.ReLU(),
        ])
        return nn.Sequential(*cnn)

    def make_linear_module(self, cnn_output_size:int, features_dim:int):
        return nn.Sequential(
            nn.Flatten(),
            nn.Linear(cnn_output_size, features_dim),
        )
    
    def cal_cnn_output_size(self, expected_input:th.Tensor):
        expected_cnn_output_size = self.dm_cnn_module(expected_input).shape
        cnn_output_size = 1
        for x in expected_cnn_output_size[1:]:
            cnn_output_size *= x
        return cnn_output_size

    def forward(self, observations) -> th.Tensor:
        return self.dm_linear_module(self.dm_cnn_module(observations))

class MMVC_A(MMVC):
    pass

class MMCC(MMVC):
    def make_cnn_module(self, input_dim:int, map_size :int = 60):
        cnn = []
        ## (w - f + 2p) / s + 1
        ## padding = "same" -> p = f // s
        cnn.extend([
            CoordConv2d(in_channels=input_dim, out_channels=32, kernel_size=1, stride=1, with_r=True),  # (B,32,60,60)
            nn.ReLU(),
            
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, stride=1),  # (B,32,58,58)
            nn.BatchNorm2d(32),    # (B,32,58,58)
            nn.ReLU(),
                
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, stride=1),  # (B,32,56,56)
            nn.BatchNorm2d(32),    # (B,32,56,56)
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),  # (B,32,28,28)
            
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, stride=1),  # (B,32,26,26)
            nn.BatchNorm2d(32),    # (B,32,26,26)
            nn.ReLU(),
            
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, stride=1),  # (B,32,24,24)
            nn.BatchNorm2d(32),    # (B,32,24,24)
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),  # (B,32,12,12)
            
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, stride=1),  # (B,32,10,10)
            nn.BatchNorm2d(32),    # (B,32,10,10)
            nn.ReLU(),
        ])
        return nn.Sequential(*cnn)
    
class MMCC_A(MMVC):
    def make_cnn_module(self, input_dim:int, map_size :int = 60):
        cnn = []
        ## (w - f + 2p) / s + 1
        ## padding = "same" -> p = f // s
        cnn.extend([
            CoordConv2d(in_channels=input_dim, out_channels=32, kernel_size=1, stride=1, with_r=True),  # (B,32,60,60)
            nn.ReLU(),
            
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, stride=1),  # (B,32,58,58)
            nn.BatchNorm2d(32),    # (B,32,58,58)
            nn.ReLU(),
                
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, stride=1),  # (B,32,56,56)
            nn.BatchNorm2d(32),    # (B,32,56,56)
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),  # (B,32,28,28)
            
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, stride=1),  # (B,32,26,26)
            nn.BatchNorm2d(32),    # (B,32,26,26)
            nn.ReLU(),
            
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, stride=1),  # (B,32,24,24)
            nn.BatchNorm2d(32),    # (B,32,24,24)
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),  # (B,32,12,12)
            
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, stride=1),  # (B,32,10,10)
            nn.BatchNorm2d(32),    # (B,32,10,10)
            nn.ReLU(),
        ])
        return nn.Sequential(*cnn)
    
class RLNav(BaseFeaturesExtractor):
    def __init__(
        self, 
        observation_space: spaces.Dict, 
        features_dim: int = 128
        ):
        super().__init__(observation_space, features_dim)

        extractors: Dict[str, nn.Module] = {}
        for key in observation_space.spaces.keys():
            if key == 'costmap':
                extractors[key] = nn.Sequential(
                    nn.Conv2d(in_channels=1, out_channels=32, kernel_size=8, stride=4, padding=3),  ## [1, 32, 60, 60] -> [1, 32, 15, 15]
                    nn.ReLU(),
                    nn.Conv2d(in_channels=32, out_channels=32, kernel_size=4, stride=2, padding=2),  ## [1, 32, 15, 15] -> [1, 32, 8, 8]
                    nn.ReLU(),
                    nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, stride=1, padding=1),  ## [1, 32, 8, 8] -> [1, 32, 8, 8]
                    nn.ReLU()
                )
            else: # path(5, 3), footprint(4, 2), goal(2,), subgoal(2,) -> 27
                extractors[key] = nn.Sequential(
                    nn.Linear(27,32),
                    nn.ReLU(),
                )
        self.extractors = nn.ModuleDict(extractors)
        self.concat_layer = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, stride=1, padding=1),  ## [B, 32, 8, 8] -> [B, 32, 8, 8]
            nn.ReLU(),
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, stride=1, padding=1),  ## [B, 32, 8, 8] -> [B, 32, 8, 8]
            nn.ReLU(),
            # nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, stride=1, padding=1),  ## [B, 32, 8, 8] -> [B, 32, 8, 8]
            # nn.ReLU(),
            nn.Flatten(), ## [B, 32, 8, 8] -> [B, 2048]
            nn.Linear(2048, features_dim), ## [B, 2048] -> [B, features_dim]
            nn.ReLU(),
            # nn.Linear(512, 512), ## [B, 512] -> [B, 512]
            # nn.ReLU(),
            # nn.Linear(512, features_dim), ## [B, 512] -> [B, 512]
        )
        # PPO에서는 V와 A를 분리할 필요 없음 - 단순히 features_dim으로 출력
        self.output_layer = nn.Linear(512, features_dim)


    def forward(self, observations: TensorDict) -> th.Tensor:
        # dict 접근을 한 번에 처리
        # t0 = time.time()
        costmap = observations['costmap']
        rlnav_infos = observations['rlnav_infos']
        
        # costmap 처리
        costmap_features = self.extractors['costmap'](costmap).squeeze(1)
        
        # rlnav_infos 처리
        robot_features = self.extractors['rlnav_infos'](rlnav_infos)
        robot_features = robot_features.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 8, 8)
        # 효율적인 덧셈 연산
        x = costmap_features + robot_features
        output = self.concat_layer(x)
        # PPO에서는 단순히 features_dim 크기의 출력만 필요
        # output = self.output_layer(x)
        # t2 = time.time()
        # print(f"cycle time for concat : {t2 - t0}")
        return output

class RLNavOrigin(BaseFeaturesExtractor):
    def __init__(
        self, 
        observation_space: spaces.Dict, 
        features_dim: int = 9
        ):
        super().__init__(observation_space, features_dim)

        extractors: Dict[str, nn.Module] = {}
        for key in observation_space.spaces.keys():
            if key == 'costmap':
                extractors[key] = nn.Sequential(
                    nn.Conv2d(in_channels=3, out_channels=32, kernel_size=8, stride=4, padding=3),  ## [1, 32, 60, 60] -> [1, 32, 15, 15]
                    nn.ReLU(),
                    nn.Conv2d(in_channels=32, out_channels=64, kernel_size=4, stride=2, padding=2),  ## [1, 64, 15, 15] -> [1, 64, 8, 8]
                    nn.ReLU(),
                    nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1),  ## [1, 64, 8, 8] -> [1, 64, 8, 8]
                    nn.ReLU()
                )
            else: # path(5, 3), footprint(4, 2), goal(2,), subgoal(2,) -> 27
                extractors[key] = nn.Sequential(
                    nn.Linear(4,64),
                    nn.ReLU(),
                )
        self.extractors = nn.ModuleDict(extractors)
        self.concat_layer = nn.Sequential(
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1),  ## [B, 64, 8, 8] -> [B, 64, 8, 8]
            nn.ReLU(),
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1),  ## [B, 64, 8, 8] -> [B, 64, 8, 8]
            nn.ReLU(),
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1),  ## [B, 64, 8, 8] -> [B, 64, 8, 8]
            nn.ReLU(),
            nn.Flatten(), ## [B, 64, 8, 8] -> [B, 4096]
            nn.Linear(4096, 512), ## [B, 4096] -> [B, 512]
            nn.ReLU(),
            nn.Linear(512, 512), ## [B, 512] -> [B, 512]
            nn.ReLU(),
            # nn.Linear(512, features_dim), ## [B, 512] -> [B, 512]
        )
        self.V = nn.Linear(512, 1)
        self.A = nn.Linear(512, 9)


    def forward(self, observations: TensorDict) -> th.Tensor:
        # dict 접근을 한 번에 처리
        # t0 = time.time()
        costmap = observations['costmap']
        rlnav_infos = observations['rlnav_infos']
        
        # costmap 처리
        costmap_features = self.extractors['costmap'](costmap).squeeze(1)
        
        # rlnav_infos 처리
        robot_features = self.extractors['rlnav_infos'](rlnav_infos)
        robot_features = robot_features.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 8, 8)
        
        # 효율적인 덧셈 연산
        x = costmap_features + robot_features
        x = self.concat_layer(x)
        V = self.V(x)
        A = self.A(x)
        Q = V + A - A.mean(dim=1, keepdim=True)
        return Q
