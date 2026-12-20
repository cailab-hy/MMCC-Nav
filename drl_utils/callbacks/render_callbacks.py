from crowd_sim.utils.robot import Robot
import threading
from crowd_sim.utils.utils import VisualColors, MAPInfo
import torch as th 
import torch.nn as nn 
import numpy as np
from ccad_2d.pose2d import inverse_pose2d
import cv2


from crowd_sim.env_manager import rendering_manager as rendering
import pyglet
from pyglet import gl

WINDOW_W, WINDOW_H = 300 , 300
COLOR = VisualColors._field_defaults 

class RenderCallback():
    def __init__(self, device, obs_key):
        self.viewer = None
        self.device = device
        self.obs_key = obs_key

    def __call__(
        self, 
        vae: nn.Module ,
        robot: Robot, 
        map_info: MAPInfo
        ):
        if self.viewer is None:
            self.viewer = rendering.Viewer(WINDOW_W, WINDOW_H)
            self.transform = rendering.Transform()
            self.time_label = pyglet.text.Label(
            '0000', font_size=12,
            x=20, y=WINDOW_H*2.5/40.00, anchor_x='left', anchor_y='center',
            color=(255,255,255,255))
            self.transform.set_scale(map_info.scale, map_info.scale)
            self.transform.set_translation(map_info.translation_x, map_info.translation_y)

            self.currently_rendering_iteration = 0
            self.image_lock = threading.Lock()

class VAE2DRenderCallback(RenderCallback):
     
    def __call__(self, vae: nn.Module, robot: Robot, map_info: MAPInfo):
        stacked_occ_np = np.array(robot.stack_ogms).astype(np.float64)

        origin_image = np.block([[stacked_occ_np[0],stacked_occ_np[1]],
                  [stacked_occ_np[2],stacked_occ_np[3]]])
        cv2.imshow('origin_occ', origin_image)
        with th.no_grad():
            recon_occ: th.Tensor
            stacked_occ_np = th.FloatTensor(stacked_occ_np)[None].to(self.device) # make batch, 4, map_size, map_size
            recon_occ ,_ ,_ = vae.forward_vae({self.obs_key :stacked_occ_np})
            if self.device != 'cou':
                recon_occ = recon_occ.cpu().numpy()[0] # escape batch

        image = np.block([[recon_occ[0],recon_occ[1]],
                  [recon_occ[2],recon_occ[3]]])
        cv2.imshow('recon_occ',image)
        cv2.waitKey(1)
