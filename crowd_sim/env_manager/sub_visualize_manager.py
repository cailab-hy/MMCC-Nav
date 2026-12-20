import numpy as np
import cv2
import threading
from omegaconf import OmegaConf

class OccVisualizeManager():
    def __init__(
        self, 
        config: OmegaConf, 
        shape: tuple,
        ):
        self.time_limit = config.env.time_limit
        self.viewer = None
        self.image_lock = threading.Lock()
        self.obs_window_name = "Observation"  # 창 이름 설정
        self.is_running = True
        self.map_size = shape

        # cv2 창 초기화
        cv2.namedWindow(self.obs_window_name, cv2.WINDOW_NORMAL)

    def render(self,
               obs: np.ndarray = None  # obs 추가
               ):
        from crowd_sim.env_manager import rendering_manager as rendering
        import pyglet
        from pyglet import gl

        if self.viewer is None:
            self.viewer = rendering.Viewer(WINDOW_W, WINDOW_H)
            self.transform = rendering.Transform()
            self.time_label = pyglet.text.Label(
                '0000', font_size=12,
                x=20, y=WINDOW_H*2.5/40.00, anchor_x='left', anchor_y='center',
                color=(255,255,255,255))
            self.transform.set_scale(100, 100)
            self.transform.set_translation(0,0)
            self.currently_rendering_iteration = 0

        with self.image_lock:
            self.currently_rendering_iteration += 1

            # 기존 환경 렌더링
            self.viewer.draw_circle(r=10, color=(0.3,0.3,0.3))
            win = self.viewer.window
            win.switch_to()
            win.dispatch_events()
            win.clear()
            gl.glViewport(0, 0, WINDOW_W, WINDOW_H)

            gl.glBegin(gl.GL_QUADS)
            gl.glColor4f(*COLOR['background'])
            gl.glVertex3f(0, WINDOW_H, 0)
            gl.glVertex3f(WINDOW_W, WINDOW_H, 0)
            gl.glVertex3f(WINDOW_W, 0, 0)
            gl.glVertex3f(0, 0, 0)
            gl.glEnd()

            self.time_label.text = ""
            self.time_label.text = "Time {} / Limit {}".format(round(robot.current_time,2), self.time_limit)
            self.time_label.draw()
            # obs를 그레이스케일 이미지로 렌더링
            if obs is not None:
                # obs shape가 (1, map_size, map_size)인 경우, 첫 번째 채널만 사용
                if obs.shape[0] == 1:
                    img = obs[0]
                else:
                    img = obs

                # # 그레이스케일 이미지로 변환
                # img = np.clip(img, 0, 255).astype(np.uint8)

                gl.glBegin(gl.GL_TRIANGLES)
                gl.glColor4f(*COLOR['direction_color'])
                gl.glVertex3f(xnose, ynose, 0)
                gl.glVertex3f(xright, yright, 0)
                gl.glVertex3f(xleft, yleft, 0)
                gl.glEnd()

    def close(self):
        if self.viewer is not None:
            self.viewer.window.clear()
            self.viewer.close()

        # cv2 창 닫기
        self.is_running = False