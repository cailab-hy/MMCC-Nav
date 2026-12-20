import numpy as np
from PIL import Image
import os
import yaml
import cv2
from crowd_sim.utils.utils import MAPInfo
from datamap2d import (
    flatten_contours,
    CMap2D
)
from omegaconf import OmegaConf
from typing import List
import crowd_sim
# import range_libc
import glob
from functools import lru_cache

WINDOW_W, WINDOW_H = 512, 512
VP_W = WINDOW_W
VP_H = WINDOW_H

class MapManager():
    """
    Fixed Map: load map from maps folder
    """

    def __init__(self, config: OmegaConf, phase:str):
        self.converter_cmap2d = CMap2D()
        self.converter_cmap2d.set_resolution(1.)
        self.path_folder = os.path.join(os.path.dirname(crowd_sim.__file__), f'maps/{phase}')
        self.map_name = [file.split('/')[-1].split('.')[0] for file in glob.glob(os.path.join(self.path_folder, '*.png'))]
        self.map_index = -1
    
    #@lru_cache(maxsize=1024)
    def generate_map(self, rng:np.random.Generator = None):
        if rng is None:
            map_name = self.map_name[self.map_index]
        else:
            map_name = rng.choice(self.map_name)
        map_info = self._set_map(self.path_folder, map_name)
        return map_info
    
    def _set_map_next(self):
        self.map_index += 1
        if self.map_index >= len(self.map_name):
            self.map_index = 0
    
    #@lru_cache(maxsize=1024)
    def _set_map(
        self, 
        map_path: str, 
        map_name: str
        ) -> MAPInfo:
        info_path = os.path.join(map_path, f'{map_name}.yaml')
        with open(info_path) as f:
            map_data = yaml.load(f, Loader=yaml.FullLoader)
        f.close()
        image_data = np.array(Image.open(os.path.join(map_path, map_data['image'])).transpose(Image.FLIP_TOP_BOTTOM).convert('L'))
        image_data[image_data>0] = 255
        height, width = image_data.shape
        map_data['resolution'] = 0.08
        obstacle_vertices = self._get_obstacle_vertices(tuple(map(tuple, image_data)), map_data['resolution'])
        scale, scale_x, scale_y, translation_x, translation_y = self._calculate_scale_and_translation(obstacle_vertices)
        flat_contours = flatten_contours(obstacle_vertices)
        rs, cs = np.where(image_data.T == 255)

        map_info = MAPInfo(name = map_name,
                            resolution = map_data['resolution'],
                            data = image_data,
                            height = height, 
                            width = width,
                            obstacle_vertices = obstacle_vertices,
                            scale = scale,
                            scale_x = scale_x,
                            origin = np.array(map_data['origin']),
                            scale_y = scale_y,
                            translation_x = translation_x,
                            translation_y = translation_y,
                            converter_cmap2d = self.converter_cmap2d,
                            flat_contours = flat_contours,
                            rs = rs, 
                            cs = cs 
                            )
        return map_info
    
    #@lru_cache(maxsize=1024)
    def _get_obstacle_vertices(
        self, 
        image_data, 
        resolution
        ) -> List:
        image_data = np.array(image_data)
        sobelx = cv2.Sobel(image_data, cv2.CV_64F, 1, 0, ksize=1)  # Sobel operator on X axis
        sobely = cv2.Sobel(image_data, cv2.CV_64F, 0, 1, ksize=1)  # Sobel operator on Y axis
        sobel = np.hypot(sobelx, sobely)
        sobel = np.uint8(sobel)
        _, binary_sobel = cv2.threshold(sobel, 50, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(binary_sobel, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return [(resolution * contour.squeeze(1)).tolist() for contour in contours]

    def _calculate_scale_and_translation(
        self, 
        obstacle_vertices,
        ):
        
        all_points = np.concatenate(obstacle_vertices)
        min_x, min_y = np.min(all_points, axis=0)
        max_x, max_y = np.max(all_points, axis=0)
        map_width = max_x - min_x
        map_height = max_y - min_y
        
        scale_x = VP_W / map_width
        scale_y = VP_H / map_height
        
        scale = min(scale_x, scale_y)  # Use the smaller scale to fit the map
        
        translation_x = -min_x * scale + (VP_W - map_width * scale) / 2
        translation_y = -min_y * scale + (VP_H - map_height * scale) / 2
        return scale, scale_x, scale_y, translation_x, translation_y
    
