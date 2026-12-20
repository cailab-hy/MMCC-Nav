import numpy as np
from crowd_sim.utils.robot import Robot
from crowd_sim.envs.datamap_sim import DataMapSim

class MPPIController:
    def __init__(self, config):
        self.config = config
        self.sim = DataMapSim(
            train_phase='train',
            map_size=self.config.robot.occ.map_size,
            max_lin_vel=self.config.expert.expert.max_lin_vel,
            max_ang_vel=self.config.expert.expert.max_ang_vel
        )
        self.num_samples = 1000
        self.horizon = 20
        self.lambda_ = 1.0
        self.noise_sigma = np.array([0.1, 0.1])  # Linear and angular velocity noise

    def sample_trajectories(self, state):
        trajectories = []
        costs = []
        for _ in range(self.num_samples):
            trajectory = [state]
            cost = 0
            _ = self.env.reset()
            for _ in range(self.horizon):
                noise = np.random.normal(0, self.noise_sigma, size=2)
                action = self.sim.() + noise
                next_state, reward, done, _ = self.sim.step(action)
                trajectory.append(next_state)
                cost += self.compute_cost(next_state)
                if done:
                    break
            trajectories.append(trajectory)
            costs.append(cost)
        return trajectories, costs

    def compute_cost(self, state):
        # state는 [5, 60, 60] 형태의 gridmap
        lidar_channel = state[0]
        subgoal_channel = state[1]
        footprint_channel = state[3]
        path_channel = state[4]

        # 비용 계산 예제
        # 1. 장애물과의 거리
        obstacle_cost = np.sum(lidar_channel > 0)

        # 2. subgoal과의 거리
        subgoal_cost = np.sum(subgoal_channel > 0)

        # 3. 로봇의 footprint와의 충돌
        footprint_cost = np.sum(footprint_channel > 0)

        # 4. 경로 유지
        path_cost = np.sum(path_channel > 0)

        # 총 비용
        total_cost = obstacle_cost + subgoal_cost + footprint_cost + path_cost
        return total_cost

    def select_best_trajectory(self, trajectories, costs):
        costs = np.array(costs)
        weights = np.exp(-costs / self.lambda_)
        best_idx = np.argmax(weights)
        return trajectories[best_idx]

    def control(self, initial_state):
        trajectories, costs = self.sample_trajectories(initial_state)
        best_trajectory = self.select_best_trajectory(trajectories, costs)
        return best_trajectory[1]  # Return the first action of the best trajectory

if __name__ == '__main__':
    # Example usage
    config_path = 'CrowdNav_Cai/crowd_nav/configs/datamap_config.yaml'
    mppi_controller = MPPIController(config_path)
    initial_state = np.zeros(3)  # Example initial state
    best_action = mppi_controller.control(initial_state)
    print("Best action:", best_action)