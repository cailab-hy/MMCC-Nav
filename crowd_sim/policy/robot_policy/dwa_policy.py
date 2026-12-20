import numpy as np
from crowd_sim.policy.policy import Policy
from crowd_sim.utils.action import ActionRot
from omegaconf import OmegaConf
import math
from enum import Enum

class RobotType(Enum):
    circle = 0
    rectangle = 1

class DWAPolicy(Policy):
    # Discrete controls shared with ``RLNavPolicy`` and ``DataMapPolicy``, so
    # every planner in the comparison is driven through the same action set.
    LINEAR_ACTIONS = (0.3, 0.0, -0.15)   # [m/s]
    ANGULAR_ACTIONS = (0.3, 0.0, -0.3)   # [rad/s]

    # Bin edges of the output filter.  A command at or beyond an edge saturates
    # to that level, anything strictly between the edges counts as idle:
    #   v <= -0.15 -> -0.15 | -0.15 < v < 0.3 -> 0.0 | v >= 0.3 -> 0.3
    #   w <= -0.3  -> -0.3  | -0.3  < w < 0.3 -> 0.0 | w >= 0.3 -> 0.3
    # Both edges are inclusive on purpose.  robot.w_max caps the search at 0.3,
    # so an exclusive lower edge would leave every right turn in the idle bin
    # while left turns still saturated, and the robot could only ever turn one way.
    LINEAR_EDGES = (-0.15, 0.3)
    ANGULAR_EDGES = (-0.3, 0.3)
    LINEAR_LEVELS = (-0.15, 0.0, 0.3)
    ANGULAR_LEVELS = (-0.3, 0.0, 0.3)

    def __init__(self, config):
        super().__init__(config)
        self.name = "dwa_policy"
        self.trainable = False
        self.multiagent_training = True
        self.kinematics = config.robot.kinematics
        self.v_pref = config.robot.v_pref
        self.time_step = config.env.time_step
        self.max_speed = OmegaConf.select(
            config, "robot.v_max", default=config.robot.v_pref
        )
        self.min_speed = OmegaConf.select(config, "robot.v_min", default=0.0)
        # All angular quantities are in rad, matching ``ActionRot.r`` which the
        # simulator applies directly.  They used to be converted from degrees,
        # which silently capped the yaw rate at 0.6 deg/s.
        self.max_yaw_rate = OmegaConf.select(config, "robot.w_max", default=0.6)  # [rad/s]
        self.max_accel = config.dwa.max_accel  # [m/ss]
        self.max_delta_yaw_rate = config.dwa.max_delta_yaw_rate  # [rad/ss]
        self.v_resolution = config.dwa.v_resolution # [m/s]
        self.yaw_rate_resolution = config.dwa.yaw_rate_resolution  # [rad/s]
        self.dt = config.env.time_step  # [s] Time tick for motion prediction
        self.predict_time = config.dwa.predict_time # [s]
        self.to_goal_cost_gain = config.dwa.to_goal_cost_gain
        self.speed_cost_gain = config.dwa.speed_cost_gain
        self.goal_dist_cost_gain = OmegaConf.select(
            config, "dwa.goal_dist_cost_gain", default=1.0
        )
        self.obstacle_cost_gain = config.dwa.obstacle_cost_gain
        self.obstacle_interval = OmegaConf.select(
            config, "dwa.obstacle_interval", default=0.3
        )  # [m] spacing used when sampling map polygon edges
        self.use_subgoal = OmegaConf.select(config, "dwa.use_subgoal", default=True)
        # Snap the emitted command onto the levels the RL policies also emit
        self.quantize_action = OmegaConf.select(
            config, "dwa.quantize_action", default=True
        )
        # NOTE: the search range must stay wider than the filter levels.  The
        # bottom bin needs a command strictly below -0.3, so clamping the search
        # to w_max = 0.3 would make right turns unreachable while left turns
        # (w >= 0.3 saturates upwards) still worked.
        self.robot_stuck_flag_cons = config.dwa.robot_stuck_flag_cons  # constant to prevent robot stucked
        if config.dwa.robot_type == 0:
            self.robot_type = RobotType.circle
        elif config.dwa.robot_type == 1:
            self.robot_type = RobotType.rectangle
        self.dynamics_weight = config.dwa.dynamics_weight
        self.stuck_action = config.dwa.stuck_action

        # if robot_type == RobotType.circle
        # Also used to check if goal is reached in both types
        self.robot_radius = config.robot.radius  # [m] for collision check
        self.obstacle_clearance = OmegaConf.select(
            config, "dwa.obstacle_clearance", default=self.robot_radius + 1.0
        )  # [m] distance beyond which obstacles stop being penalised

        # if robot_type == RobotType.rectangle
        self.robot_width = config.dwa.robot_width  # [m] for collision check
        self.robot_length = config.dwa.robot_length  # [m] for collision check
        # obstacles [x(m) y(m), ....]
        self.ob = np.empty((0, 2), dtype=float)
        # densified static obstacles, cached per map
        self._static_ob = np.empty((0, 2), dtype=float)
        self._static_ob_key = None
        self.last_action = self.stuck_action
        self._command = (0.0, 0.0)  # planner's own unfiltered command

    def __call__(self, raw_action):
        """Convert the environment's MultiDiscrete action to robot controls.

        This is the same adapter contract used by ``RLNavPolicy``.  Keeping it
        here allows ``dwa_policy`` to be selected through ``policy_factory``
        without special-casing the environment's stepping code.
        """
        if isinstance(raw_action, ActionRot):
            return raw_action

        action = np.asarray(raw_action).reshape(-1)
        if action.size != 2:
            raise ValueError(
                "dwa_policy expects [linear_action, angular_action]"
            )

        linear_action, angular_action = (int(action[0]), int(action[1]))
        if linear_action not in range(3) or angular_action not in range(3):
            raise ValueError("dwa_policy action values must be in [0, 2]")

        linvel = self.LINEAR_ACTIONS[linear_action]
        angvel = self.ANGULAR_ACTIONS[angular_action]
        return ActionRot(linvel, angvel)
        
        
    @property
    def robot_type(self):
        return self._robot_type

    @robot_type.setter
    def robot_type(self, value):
        if not isinstance(value, RobotType):
            raise TypeError("robot_type must be an instance of RobotType")
        self._robot_type = value
    
    # Add rectangular obstacles with circular robot
    def rectangle_obstacle_circle_robot(self, x, y, robot_radius):
        interval = robot_radius
        obstacle = []
        obstacle.append([x[1], y[1]])
        for i in np.arange(x[0], x[1], interval):
            new_pos_1 = [i, y[0]]
            new_pos_2 = [i, y[1]]
            if new_pos_1 not in obstacle:
                obstacle.append(new_pos_1)
            if new_pos_2 not in obstacle:
                obstacle.append(new_pos_2)
    
        for j in np.arange(y[0], y[1], interval):
            new_pos_1 = [x[0], j]
            new_pos_2 = [x[1], j]
            if new_pos_1 not in obstacle:
                obstacle.append(new_pos_1)
            if new_pos_2 not in obstacle:
                obstacle.append(new_pos_2)
        return np.array(obstacle)
    
    # Add circular obstacles with rectangular robot    
    def circle_obstacle_rectangle_robot(self, center, radius, robot_width, robot_length):    
        min_side = min(robot_width, robot_length)
        theta = np.arccos((radius ** 2 + radius ** 2 - min_side ** 2) / (2*radius*radius))
        n = int(np.floor(2 * np.pi / theta))
        obstacle = []
        curr = [center[0], center[1]+radius]
        obstacle.append(curr)
        for i in range(n):
            curr = [center[0]+np.sin(theta*(i+1))*radius, center[1]+np.cos(theta*(i+1))*radius]
            if curr not in obstacle:
                obstacle.append(curr)
        return np.array(obstacle)
    
    # Add circular robot with circular robots
    def circle_obstacle_circle_robot(self, center, radius, robot_radius):
        min_side = robot_radius
        theta = np.arccos((radius ** 2 + radius ** 2 - min_side ** 2) / (2*radius*radius))
        n = int(np.floor(2 * np.pi / theta))
        obstacle = []
        curr = [center[0], center[1]+radius]
        obstacle.append(curr)
        for i in range(n):
            curr = [center[0]+np.sin(theta*(i+1))*radius, center[1]+np.cos(theta*(i+1))*radius]
            if curr not in obstacle:
                obstacle.append(curr)
        return np.array(obstacle)
    
    def _densify_polygon(self, vertices, interval):
        """Sample points along the polygon edges, not just on its corners."""
        points = []
        for start, end in zip(vertices[:-1], vertices[1:]):
            edge = end - start
            length = float(np.hypot(edge[0], edge[1]))
            n = max(int(np.ceil(length / interval)), 1)
            points.append(start + np.outer(np.arange(n), edge / n))
        points.append(vertices[-1:])
        return np.concatenate(points, axis=0)

    def _static_obstacles(self, map_info):
        """Point cloud of the map contours, cached because the map is static.

        ``flat_contours`` rows are ``[polygon id, x, y]``, so the coordinates
        have to be sliced out per polygon before the edges can be sampled.
        """
        key = getattr(map_info, "name", None)
        if key is not None and key == self._static_ob_key:
            return self._static_ob

        flat = np.asarray(map_info.flat_contours, dtype=float).reshape(-1, 3)
        parts = []
        for polygon_id in np.unique(flat[:, 0]):
            vertices = flat[flat[:, 0] == polygon_id][:, 1:3]
            if len(vertices) >= 2:
                parts.append(self._densify_polygon(vertices, self.obstacle_interval))
            elif len(vertices) == 1:
                parts.append(vertices)

        self._static_ob = (
            np.concatenate(parts, axis=0) if parts else np.empty((0, 2), dtype=float)
        )
        self._static_ob_key = key
        return self._static_ob

    def set_obstacle(self, map_info, humans):
        """Build DWA obstacle points from the current simulator state."""
        obstacle_parts = []
        static_obstacles = self._static_obstacles(map_info)
        if static_obstacles.size:
            obstacle_parts.append(static_obstacles)

        for human in humans:
            obstacle_parts.append(
                self.circle_obstacle_circle_robot(
                    [human.px, human.py], human.radius, self.robot_radius
                )
            )

        self.ob = (
            np.concatenate(obstacle_parts, axis=0)
            if obstacle_parts
            else np.empty((0, 2), dtype=float)
        )

    
    def motion(self, x, u, dt):
        """
        motion model
        """
        output = x.copy()
        output[2] += u[1] * dt
        output[0] += u[0] * math.cos(output[2]) * dt
        output[1] += u[0] * math.sin(output[2]) * dt
        output[3] = u[0]
        output[4] = u[1]

        return output


    def calc_dynamic_window(self, x):
        """
        calculation dynamic window based on current state x
        """

        # Dynamic window from robot specification
        Vs = [self.min_speed, self.max_speed,
              -self.max_yaw_rate, self.max_yaw_rate]

        # Dynamic window from motion model
        Vd = [x[3] - self.max_accel * self.dt,
              x[3] + self.max_accel * self.dt,
              x[4] - self.max_delta_yaw_rate * self.dt,
              x[4] + self.max_delta_yaw_rate * self.dt]

        #  [v_min, v_max, yaw_rate_min, yaw_rate_max]
        dw = [max(Vs[0], Vd[0]), min(Vs[1], Vd[1]),
              max(Vs[2], Vd[2]), min(Vs[3], Vd[3])]
        # print("dw: ", dw)
        return dw

    # Predict trajectory in the next time period with input transitional velocity v and angular velocity y
    # In general, it gets trajectory by calculating the states in from t to t + dt * n 
    # where (dt * n) <= predict time and n = predict_time/dt
    # and then stack the states to get the trajectory 
    def predict_trajectory(self, x_init, v, y):
        """
        predict trajectory with an input
        """

        x = np.array(x_init)
        trajectory = np.array(x)
        time = 0
        while time <= self.predict_time:
            x = self.motion(x, [v, y], self.dt)
            trajectory = np.vstack((trajectory, x))
            time += self.dt

        return trajectory


    def calc_control_and_trajectory(self, x, dw, goal, ob):
        """
        calculation final input with dynamic window
        """

        x_init = x[:]
        min_cost = float("inf")
        best_u = [0.0, 0.0]
        best_trajectory = np.array([x])
        best_action = self.stuck_action

        for v, y, action in self._candidates(x, dw):
            trajectory = self.predict_trajectory(x_init, v, y)
            # calc cost
            # Measure the progress towards the goal location. It is maximal if the robot moves directly towards the target
            to_goal_cost = self.to_goal_cost_gain * self.calc_to_goal_cost(trajectory, goal)
            # How much of the gap to the goal is left when the horizon ends
            goal_dist_cost = self.goal_dist_cost_gain * self.calc_goal_dist_cost(trajectory, goal)
            # The forward velocity of the robot and supports fast movements
            speed_cost = self.speed_cost_gain * (self.max_speed - trajectory[-1, 3])
            # The distance to the closest obstacle on the trajectory
            ob_cost = self.obstacle_cost_gain * self.calc_obstacle_cost(trajectory, ob)

            final_cost = to_goal_cost + goal_dist_cost + speed_cost + ob_cost

            # search minimum trajectory
            if min_cost >= final_cost:
                min_cost = final_cost
                best_u = [v, y]
                best_trajectory = trajectory
                best_action = action

        # The robot is frozen: turn in place to look for a way out.  The yaw
        # command stays inside the robot's limits -- the old code used
        # max_delta_yaw_rate, an acceleration, as a velocity.  The chosen yaw
        # has to be idle too, otherwise a deliberate in-place turn towards the
        # goal gets overridden and the robot can only ever rotate one way.
        if abs(best_u[0]) < self.robot_stuck_flag_cons \
                and abs(best_u[1]) < self.robot_stuck_flag_cons \
                and abs(x[3]) < self.robot_stuck_flag_cons:
            best_u[1] = -self.max_yaw_rate
            best_action = self.stuck_action

        return best_u, best_trajectory, best_action

    def _candidates(self, x, dw):
        """``(v, yaw_rate, action index)`` triples the search may pick from."""
        v_start = x[3]
        y_start = x[4]
        # weights of turtle robot dynamics
        sigma1 = 3.65
        sigma2 = 4.51
        sigma3 = 0.85
        sigma4 = 0.22
        value = [-1, 0, 1]
        candidates = []
        for i in range(3):
            # Candidates are clipped into the dynamic window instead of being
            # discarded.  Dropping them deadlocks the planner whenever the
            # resolution exceeds what one time step can reach (v_resolution >
            # max_accel * dt), because then the "accelerate" candidate is never
            # admissible and the robot can never leave v = 0.
            v_d = float(np.clip(v_start + value[i] * self.v_resolution, dw[0], dw[1]))
            v = self._apply_dynamics(v_start, v_d, sigma1, sigma3, dw[0], dw[1])

            for j in range(3):
                y_d = float(np.clip(y_start + value[j] * self.yaw_rate_resolution, dw[2], dw[3]))
                y = self._apply_dynamics(y_start, y_d, sigma2, sigma4, dw[2], dw[3])
                candidates.append((v, y, 3 * i + j))

        return candidates

    def _apply_dynamics(self, current, command, tau, damping, low, high):
        """First order motor model of the differential base.

        ``dynamics_weight = 0`` bypasses it and issues the commanded velocity
        directly, which is what the simulator models: ``robot.step`` applies
        ``ActionRot`` with no actuator lag at all.
        """
        if self.dynamics_weight <= 0.0:
            return command
        nxt = current + (-(damping / tau) * current + command / tau) * self.dt * self.dynamics_weight
        return float(np.clip(nxt, low, high))


    def calc_obstacle_cost(self, trajectory, ob):
        """
        calc obstacle cost inf: collision
        """
        if len(ob) == 0:
            return 0.0

        ox = ob[:, 0]
        oy = ob[:, 1]
        dx = trajectory[:, 0] - ox[:, None]
        dy = trajectory[:, 1] - oy[:, None]
        r = np.hypot(dx, dy)

        min_r = float(np.min(r))
        if min_r <= self.robot_radius:
            # Colliding trajectories are ranked by how much room they still
            # leave, so the search keeps discriminating when every candidate is
            # in collision instead of falling back on an arbitrary one.
            return 1e4 - min_r
        if min_r >= self.obstacle_clearance:
            return 0.0

        # Ramp from 0 at the clearance distance to 1 on contact.  The 1/min_r
        # form this replaces still charged ~0.4 for an obstacle 2.5 m away,
        # which outweighed the speed reward and made the robot crawl.
        return (self.obstacle_clearance - min_r) / (self.obstacle_clearance - self.robot_radius)


    def calc_to_goal_cost(self, trajectory, goal):
        """
            calc to goal cost with angle difference
        """

        dx = goal[0] - trajectory[-1, 0]
        dy = goal[1] - trajectory[-1, 1]
        error_angle = math.atan2(dy, dx)
        cost_angle = error_angle - trajectory[-1, 2]
        cost = abs(math.atan2(math.sin(cost_angle), math.cos(cost_angle)))

        return cost

    def calc_goal_dist_cost(self, trajectory, goal):
        """Closest the trajectory ever gets to the goal.

        Heading alone gives the robot no reason to approach, so it drives past
        the goal and orbits it forever instead of settling inside
        ``reward.goal_resolution``.

        Scoring the closest approach rather than the end of the horizon matters
        for the discrete action set: the slowest forward option still covers
        ``0.3 * predict_time`` = 0.9 m, so an endpoint score can never resolve a
        0.2 m goal tolerance and standing still wins from ~0.45 m out.
        """
        return float(np.min(np.hypot(goal[0] - trajectory[:, 0], goal[1] - trajectory[:, 1])))

    def dwa_control(self, x, goal, ob):
        """
        Dynamic Window Approach control
        """
        dw = self.calc_dynamic_window(x)

        u, trajectory, best_action = self.calc_control_and_trajectory(x, dw, goal, ob)

        return u, trajectory, best_action

    def _get_goal(self, robot):
        """Steer at the pure pursuit look-ahead point, not the final goal.

        DWA only avoids obstacles locally, so aiming straight at a goal 10-15 m
        away drives it into the map geometry.  The look-ahead point rides the
        global plan and collapses onto the final goal at the end of the path,
        so ``reach_goal_check`` still terminates the episode.
        """
        if not self.use_subgoal or getattr(robot, "path", None) is None:
            return [robot.gx, robot.gy]
        position = np.array([robot.px, robot.py], dtype=np.float32)
        subgoal = robot.pure_pursuit.find_subgoal(robot.path, position)
        return [float(subgoal[0]), float(subgoal[1])]

    def _nearby_obstacles(self, robot):
        """Keep only the obstacles a predicted trajectory could ever reach."""
        if not self.ob.size:
            return self.ob
        horizon = self.max_speed * self.predict_time + self.robot_radius + 1.0
        distance = np.hypot(self.ob[:, 0] - robot.px, self.ob[:, 1] - robot.py)
        return self.ob[distance <= horizon]

    @staticmethod
    def _quantize(value, edges, levels):
        """Snap a velocity onto ``levels``, saturating at the ``edges``."""
        if value <= edges[0]:
            return levels[0]
        if value >= edges[1]:
            return levels[2]
        return levels[1]

    def filter_control(self, control):
        """Clip the planner's command onto the RL policies' velocity levels."""
        linvel = self._quantize(control[0], self.LINEAR_EDGES, self.LINEAR_LEVELS)
        angvel = self._quantize(control[1], self.ANGULAR_EDGES, self.ANGULAR_LEVELS)
        # Flat index, for anyone recording expert demonstrations
        self.last_action = (
            3 * self.LINEAR_ACTIONS.index(linvel) + self.ANGULAR_ACTIONS.index(angvel)
        )
        return ActionRot(linvel, angvel)

    def predict(self, robot, humans, map_info):
        """Calculate the next velocity command from the current sim state."""
        goals = self._get_goal(robot)
        self.set_obstacle(map_info, humans)
        ob = self._nearby_obstacles(robot)
        if robot.action is None:  # episode reset
            self._command = (0.0, 0.0)
        # The dynamic window advances on the planner's own previous command,
        # not on the filtered one.  From a standstill DWA can only reach
        # max_accel * dt = 0.075 m/s in a step, which the filter maps back to
        # 0.0, so feeding the output back would pin the search at v = 0 forever.
        velocity, yaw_rate = self._command
        state = np.array([robot.px, robot.py, robot.theta, velocity, yaw_rate])
        control, _, best_action = self.dwa_control(state, goals, ob)
        self._command = (control[0], control[1])
        if self.quantize_action:
            return self.filter_control(control)  # also sets last_action
        self.last_action = best_action
        return ActionRot(control[0], control[1])


# Backward compatibility for code that imported the original class name.
DWA = DWAPolicy
    
