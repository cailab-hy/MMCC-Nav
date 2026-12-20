import numpy as np
from omegaconf import OmegaConf
from crowd_sim.utils.human import Human
from crowd_sim.utils.robot import Robot
from typing import List
import cv2
import threading
from crowd_sim.utils.utils import MAPInfo, VisualColors, apply_rotation
from ccad_2d.pose2d import inverse_pose2d

from crowd_sim.env_manager import rendering_manager as rendering
import pyglet
from pyglet import gl
display = pyglet.canvas.get_display()
default_screen = display.get_default_screen()
# WINDOW_W, WINDOW_H = int(default_screen.width/2), int(default_screen.height/2)
WINDOW_W, WINDOW_H = 864, 558
SIDE_WINDOW_W = 60

COLOR = VisualColors._field_defaults 
import time
import numpy as np


class VisualizeManager():
    def __init__(
        self, 
        config: OmegaConf, 
        ):
        self.time_limit = config.env.time_limit
        self.robocentric = config.env.robocentric
        self.viewer = None
        self.kinematics = config.robot.kinematics
        self.human_num = config.env.human_num

    def render(
        self,
        robot: Robot,
        map_info: MAPInfo,
        humans: List[Human],
        which_visible: List[bool],
        phase: str,
        occ: np.ndarray = None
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

        def make_circle(c, r, res=10):
            thetas = np.linspace(0, 2*np.pi, res+1)[:-1]
            verts = np.zeros((res, 2))
            verts[:,0] = c[0] + r * np.cos(thetas)
            verts[:,1] = c[1] + r * np.sin(thetas)
            return verts

        with self.image_lock:
                
            self.currently_rendering_iteration += 1

            self.viewer.draw_circle(r=10, color=(0.3,0.3,0.3))
            win = self.viewer.window
            win.switch_to()
            win.dispatch_events()
            win.clear()
            gl.glViewport(0, 0, WINDOW_W, WINDOW_H)

            gl.glBegin(gl.GL_QUADS)
            gl.glColor4f(*COLOR['background'])
            # gl.glVertex3f(x, y, z)
            gl.glVertex3f(0, WINDOW_H, 0)
            gl.glVertex3f(WINDOW_W, WINDOW_H, 0)
            gl.glVertex3f(WINDOW_W, 0, 0)
            gl.glVertex3f(0, 0, 0)
            gl.glEnd()

            if self.robocentric:
                rx = robot.px
                ry = robot.py
                rth = robot.theta
                T_sim_in_robot = inverse_pose2d(np.array([rx, ry, rth]))
                rot = np.pi / 2.
                scale = 30
                trans = (WINDOW_W / 2., WINDOW_H / 2.)
                T_sim_in_robocentric = [
                    trans[0] + scale * (T_sim_in_robot[0] * np.cos(rot) - T_sim_in_robot[1] * np.sin(rot)),
                    trans[1] + scale * (T_sim_in_robot[0] * np.sin(rot) + T_sim_in_robot[1] * np.cos(rot)),
                    T_sim_in_robot[2] + rot,
                ]
                self.transform.set_translation(T_sim_in_robocentric[0], T_sim_in_robocentric[1])
                self.transform.set_rotation(T_sim_in_robocentric[2])
                self.transform.set_scale(scale, scale)

            self.transform.enable()
            if len(humans) > 0:
                for idx ,human in enumerate(humans):
                    px = human.px
                    py = human.py
                    angle = np.arctan2(human.vy, human.vx)
                    r = human.radius
                    poly = make_circle((px, py), r)
                    gl.glBegin(gl.GL_POLYGON)
                    if len(which_visible) != 0 and  which_visible[idx]:
                        if human.can_see_robot:
                            gl.glColor4f(*COLOR['robot_visible_human'])
                        else:
                            gl.glColor4f(*COLOR['visible_human'])
                    else:
                        gl.glColor4f(*COLOR['unvisible_human'])
                    for vert in poly:
                        gl.glVertex3f(vert[0], vert[1], 0)
                    gl.glEnd()
                    # Direction triangle
                    xnose = px + r * np.cos(angle)
                    ynose = py + r * np.sin(angle)
                    xright = px + 0.3 * r * -np.sin(angle)
                    yright = py + 0.3 * r * np.cos(angle)
                    xleft = px - 0.3 * r * -np.sin(angle)
                    yleft = py - 0.3 * r * np.cos(angle)
                    gl.glBegin(gl.GL_TRIANGLES)
                    gl.glColor4f(*COLOR['direction_color'])
                    gl.glVertex3f(xnose, ynose, 0)
                    gl.glVertex3f(xright, yright, 0)
                    gl.glVertex3f(xleft, yleft, 0)
                    gl.glEnd()

            for poly in map_info.obstacle_vertices:
                gl.glBegin(gl.GL_LINE_LOOP)
                gl.glColor4f(*COLOR['obstacle_color'])
                for vert in poly:
                    gl.glVertex3f(vert[0], vert[1], 0)
                gl.glEnd()

            scan = robot.scan
            angles = robot.angles

            px = robot.px
            py = robot.py
            if self.kinematics == 'holonomic':
                angle = np.arctan2(robot.vy,robot.vx)
            else:
                angle = robot.theta
            r = robot.radius
            xgoal = robot.gx
            ygoal = robot.gy
            x_ray_ends = px + scan * np.cos(angles)
            y_ray_ends = py + scan * np.sin(angles)
            for ray_idx in range(len(scan)):
                end_x = x_ray_ends[ray_idx]
                end_y = y_ray_ends[ray_idx]
                gl.glBegin(gl.GL_LINE_LOOP)
                gl.glColor4f(*COLOR['lidar_color'])
                gl.glVertex3f(px, py, 0)
                gl.glVertex3f(end_x, end_y, 0)
                gl.glEnd()

            poly = robot.footprint
            gl.glBegin(gl.GL_LINE_LOOP)
            gl.glColor4f(*COLOR['robot_color'])
            for vert in poly:
                rotated_vert = apply_rotation(np.array([vert[0], vert[1]]), angle)
                gl.glVertex3f(rotated_vert[0] + px, rotated_vert[1] + py, 0)
            gl.glEnd()
            xnose = px + r * np.cos(angle)
            ynose = py + r * np.sin(angle)
            xright = px + 0.3 * r * -np.sin(angle)
            yright = py + 0.3 * r * np.cos(angle)
            xleft = px - 0.3 * r * -np.sin(angle)
            yleft = py - 0.3 * r * np.cos(angle)
            gl.glBegin(gl.GL_TRIANGLES)
            gl.glColor4f(*COLOR['direction_color'])
            gl.glVertex3f(xnose, ynose, 0)
            gl.glVertex3f(xright, yright, 0)
            gl.glVertex3f(xleft, yleft, 0)
            gl.glEnd()

            ## draw goal
            gl.glPointSize(15)
            gl.glBegin(gl.GL_POINTS)
            gl.glColor4f(*COLOR['goal_color'])
            gl.glVertex3f(xgoal, ygoal, 0)
            gl.glEnd()

            # draw global path
            gl.glBegin(gl.GL_LINE_STRIP)
            for point in robot.path:
                gl.glVertex3f(point[0], point[1], 0)
            gl.glColor4f(*COLOR['path_color'])
            gl.glEnd()

            ## draw subgoal
            gl.glBegin(gl.GL_TRIANGLES)
            gl.glColor4f(*COLOR['subgoal_color'])
            sub_goal = robot.subgoal
            triangle = make_circle(sub_goal, r, res=3)
            for vert in triangle:
                gl.glVertex3f(vert[0], vert[1], 0)
            gl.glEnd()

            # if occ is not None:
            #     print("occ is not None, occ.shape: ", occ.shape)
            #     gl.glViewport(WINDOW_W, 0, SIDE_WINDOW_W, SIDE_WINDOW_W)
            #     gl.glBegin(gl.GL_QUADS)
            #     gl.glColor4f(*COLOR['occ_background'])
            #     gl.glVertex3f(WINDOW_W, SIDE_WINDOW_W, 0)
            #     gl.glVertex3f(WINDOW_W+SIDE_WINDOW_W, SIDE_WINDOW_W, 0)
            #     gl.glVertex3f(WINDOW_W+SIDE_WINDOW_W, 0, 0)
            #     gl.glVertex3f(WINDOW_W, 0, 0)
            #     gl.glEnd()
                # occ_image = pyglet.image.ImageData(occ.shape[1], occ.shape[0], 'RGB', occ.tobytes())
                # occ_image.blit(WINDOW_W, 0, width=SIDE_WINDOW_W, height=SIDE_WINDOW_W)

            self.transform.disable()
            
            ## draw texts (time, limit, steps..)
            self.time_label.text = ""
            self.time_label.text = "Time {} \t 4/ Limit {}".format(round(robot.current_time,2), self.time_limit)
            self.time_label.draw()
            if not robot.return_rgb_array:
                win.flip()
                
            arr = None
            if robot.return_rgb_array:
                buffer = pyglet.image.get_buffer_manager().get_color_buffer()
                image_data = buffer.get_image_data()
                arr = np.frombuffer(image_data.get_data(), dtype=np.uint8)
                arr = arr.reshape(buffer.height, buffer.width, 4)
                arr = arr[::-1,:,0:3]
            return arr if robot.return_rgb_array else self.viewer.isopen

    def close(self):
        if self.viewer is not None:
            self.viewer.window.clear()
            self.viewer.close()