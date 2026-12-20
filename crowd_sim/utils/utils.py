import numpy as np
from collections import namedtuple
from numba import jit 

VisualColors = namedtuple('Colors',
                          [
                        'background',
                        'visible_human',
                        'unvisible_human',
                        'robot_visible_human',
                        'direction_color',
                        'obstacle_color',
                        'lidar_color',
                        'robot_color',
                        'goal_color',
                        'subgoal_color',
                        'path_color',
                        'mlp_path_color',
                        'cutoff_mlp_path_color',
                        'occ_background',
                           ],
                        defaults = (
                        np.array([0.1, 0.8, 0.4 ,1.0]), #background
                        np.array([1., 0.3, 0.3, 1.0]), #visible_human 
                        np.array([0.3, 0., 0., 1.0]),#unvisible_human 
                        np.array([0.3, 1., 0.3, 1.0]),#robot_visible_human 
                        np.array([0.3, 0.3, 0.3, 1.0]),#direction_color 
                        np.array([0.3, 0.3, 0.3, 1.0]),#obstacle_color 
                        np.array([1., 0., 0., 0.1]),#lidar_color 
                        np.array([1., 1., 1., 1.]),#robot_color 
                        np.array([1., 1., 0.3, 1.]),#goal_color 
                        np.array([1., 0.3, 1., 1.]),#subgoal_color 
                        np.array([1., 0., 1., 1.]),#path_color 
                        np.array([1., 0., 0., 1.]),#mlp_path_color 
                        np.array([1., 1., 0., 1.]),#cutoff_mlp_path_color 
                        np.array([1., 1., 1., 1.]),
                         )
                          )

MAPInfo = namedtuple('MAP_INFO', 
                      ['name',
                       'data', 
                      'scale',
                      'scale_x',
                      'scale_y',
                      'origin',
                      'translation_x',
                      'translation_y',
                       'resolution',
                       'width',
                       'height',
                       'obstacle_vertices',
                       'converter_cmap2d',
                       'flat_contours',
                       'rs', 
                       'cs'
                       ])


MapPoint = namedtuple('MapPoint', 
                      ['robot_path',
                       'able_pose',
                       'able_ij'
                       ])
# @jit(nopython=True)
def batch_ij_to_xy(ij:np.ndarray, resolution: float, origin: np.ndarray):
    i, j = np.split(ij, 2, axis=-1)
    x = (i + 0.5) * resolution + origin[0]
    y = (j + 0.5) * resolution + origin[1]
    # return np.concatenate([x, y], axis=-1)
    return np.column_stack((x, y))

def ij_to_xy(ij, map_info: MAPInfo):
    ij = np.array(ij)[None, :]
    return batch_ij_to_xy(ij,  map_info.resolution, map_info.origin)[0]

def observation_to_dict(observation, num_scan_stack, n_angles):
    # Return multiple useful information separated from a stacked observation
    scan_stack = observation[:num_scan_stack * n_angles]
    scan = observation[(num_scan_stack - 1) * n_angles:num_scan_stack * n_angles]
    other = observation[num_scan_stack * n_angles:]
    prev_pose = other[:2]
    pose = other[2:4]
    vel = other[4:6]
    yaw = other[6]
    return dict(
        scan_stack=scan_stack,
        scan=scan,
        prev_pose=prev_pose,
        pose=pose,
        vel=vel,
        yaw=yaw        
    )

def apply_rotation(vert, theta):
    rotation_matrix = np.array([
        [np.cos(theta), -np.sin(theta)],
        [np.sin(theta), np.cos(theta)]
    ])
    return np.dot(rotation_matrix, vert)

# rescale angle to be in [-pi, pi]
def angle_correction(angle):
    angle = np.arctan2(
        np.sin(angle), np.cos(angle)
    ) 
    return angle


def translation_matrix_from_xyz(
    x, y, z
):
    return np.array([
        [1., 0., 0., x],
        [0., 1., 0., y],
        [0., 0., 1., z],
        [0., 0., 0., 1.]
    ])


def quaternion_matrix_from_yaw(
    yaw
):
    return np.array([
        [np.cos(yaw), -np.sin(yaw), 0., 0.],
        [np.sin(yaw), np.cos(yaw), 0., 0.],
        [0., 0., 1., 0.],
        [0., 0., 0., 1.]
    ])


def transform_xy(
    translation_matrix,
    quaternion_matrix,
    xy # (2)
):
    result = transform_xys(
        translation_matrix,
        quaternion_matrix,
        xy[None]
    )
    return result[0]


def transform_xys(
    translation_matrix,
    quaternion_matrix,
    xys # (batch, 2) 
):
    mat = np.dot(translation_matrix, quaternion_matrix)

    padded_xys = np.zeros((xys.shape[0], xys.shape[1] + 2))
    padded_xys[:, :2] = xys
    padded_xys[:, 2] = 0.
    padded_xys[:, 3] = 1.

    result = np.dot(mat, padded_xys.T).T
    result = result[:, :2]
    return result


