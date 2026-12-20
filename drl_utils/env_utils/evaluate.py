import warnings, os, crowd_sim, glob
import pandas as pd
import gymnasium as gym
import numpy as np
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
from stable_baselines3.common import type_aliases
from stable_baselines3.common.vec_env import VecEnv, VecMonitor, is_vecenv_wrapped
"""
mimic stable-baselines3
"""
from crowd_sim.utils.info import Collision, ReachGoal, Timeout
from crowd_sim.utils.robot import Robot
from crowd_sim.utils.utils import MAPInfo
from torch.utils.tensorboard import SummaryWriter
import time

def callback_with_map(map_results:Dict[str, Any], phase:str, infos: List[Any], dones: bool):
    info = infos[0]
    if dones:
        for map_name, results in map_results.items():
            if info['map_name'] == map_name:
                ep_info = info.get("info").get("info")
                if isinstance(ep_info, Collision):
                    results['Collision'] += 1

                elif isinstance(ep_info, Timeout):
                    results['Timeout'] += 1
                
                elif isinstance(ep_info, ReachGoal):
                    results['ReachGoal'] += 1
                results[f'total_{phase}'] += 1
                
def create_plot(
    plot, paper, guide_path, start_point, goal_point, 
    robot_poses, obstacle_poses, n_humans, 
    model_name, episode_idx, 
    image_folder, sub_image_name:str="",
    single_point:bool=False,
    reached_goal:bool=False
):
    paper.scatter(guide_path[:, 0], guide_path[:, 1], c=np.linspace(0.3, 0.7, len(guide_path)),cmap='Blues', s=4)  # guide path
    paper.scatter(start_point[0], start_point[1], c='black', s=50, marker='*')  # start point
    paper.scatter(goal_point[0], goal_point[1], c='yellow', s=50, marker='*')  # goal point
    
    if single_point:
        paper.scatter(robot_poses[-4:,0], robot_poses[-4:,1], c=np.linspace(0.3, 0.7, 4),cmap='Reds', s=10)  # moved path
        for i in range(n_humans):
            paper.scatter(obstacle_poses[i][-4:,0], obstacle_poses[i][-4:,1], c=np.linspace(0.3, 0.7, 4), cmap='Greens', s=2)  # obstacle path
    else:
        paper.scatter(robot_poses[:, 0], robot_poses[:, 1], c=np.linspace(0.3, 0.7, len(robot_poses)),cmap='Reds', s=10)  # moved path
        for i in range(n_humans):
            num_points = obstacle_poses[i].shape[0]
            colors = np.linspace(0, 1, num_points)
            paper.scatter(
                obstacle_poses[i][:, 0], 
                obstacle_poses[i][:, 1], 
                c=colors,
                cmap='Greens',
                s=1
            )  # obstacle path
    paper.set_title(f'{model_name} - Episode {episode_idx + 1}')
    paper.set_xlabel('X')
    paper.set_ylabel('Y')
    if sub_image_name != "":
        image_path = os.path.join(image_folder, f'episode_{episode_idx + 1}_{sub_image_name}.png')
    else:
        if reached_goal:
            image_path = os.path.join(image_folder, "success", f'episode_{episode_idx + 1}_reached_goal.png')
            plot.savefig(image_path)
        image_path = os.path.join(image_folder, f'episode_{episode_idx + 1}.png')
    plot.savefig(image_path)
    paper.clear()

def evaluate_policy(
    model: Union["type_aliases.PolicyPredictor"],
    env: Union[gym.Env, VecEnv],
    n_eval_episodes: int = 10,
    deterministic: bool = True,
    render: bool = False,
    callback: Optional[Callable[[Dict[str, Any], Dict[str, Any]], None]] = None,
    warn: bool = True,
    phase:str ='test',
    test_case: int = -1,
    device: str = 'cuda',
    writer: SummaryWriter = None,
    n_calls: int = 0,
    save_data: bool = False,
    data_folder_name: str = None,
    model_name: str = None,
    scene_info: Optional[List[str]] = None,
) -> Union[Tuple[float, float], Tuple[List[float], List[int]]]:
    
    is_monitor_wrapped = False
    excel_writer = None
    if save_data:
        data_folder = os.path.join(os.getcwd(), f'path_data', f'{model_name}', f'{data_folder_name}')
        os.makedirs(data_folder, exist_ok=True)
        excel_path = os.path.join(data_folder, f'{model_name}_data.xlsx')
        excel_writer = pd.ExcelWriter(excel_path, engine='openpyxl')
        
    # Avoid circular import
    from stable_baselines3.common.monitor import Monitor

    is_monitor_wrapped = is_vecenv_wrapped(env, VecMonitor) or env.env_is_wrapped(Monitor)[0]

    if not is_monitor_wrapped and warn:
        warnings.warn(
            "Evaluation environment is not wrapped with a ``Monitor`` wrapper. "
            "This may result in reporting modified episode lengths and rewards, if other wrappers happen to modify these. "
            "Consider wrapping environment first with ``Monitor`` wrapper.",
            UserWarning,
        )
    n_envs = env.num_envs
    if n_envs >1:
        raise ValueError('only one env are able to test.')
    path_folder = os.path.join(os.path.dirname(crowd_sim.__file__), f'maps/{phase}')
    map_results = {file.split('/')[-1].split('.')[0]: {'ReachGoal':0, 'Collision':0, 'Timeout':0 , f'total_{phase}': 0} 
                     for file in glob.glob(os.path.join(path_folder, '*.png'))}
    map_names = list(map_results.keys())
    
    total_episodes = n_eval_episodes
    if phase == 'fixed_scene':
        total_episodes = len(map_names) * n_eval_episodes
    observations = env.reset()
    path_efficiencies = []
    total_lengths = []
    total_moved_distances = []
    average_speeds = []
    reached_goals = []
    time_per_step = 0.25
    elepsed_time = []
    
    # VecEnv 타입 확인 및 환경 객체 접근 방법 결정
    def get_env_attr(attr_name: str, index: int = 0):
        """VecEnv 타입에 관계없이 환경 속성에 접근하는 헬퍼 함수"""
        try:
            # 먼저 직접 접근 시도 (DummyVecEnv)
            if hasattr(env, 'envs'):
                return getattr(env.envs[index], attr_name)
            # VecNormalize 래퍼가 있는 경우
            elif hasattr(env, 'venv') and hasattr(env.venv, 'envs'):
                return getattr(env.venv.envs[index], attr_name)
            # SubprocVecEnv의 경우 get_attr 사용
            else:
                return env.get_attr(attr_name, [index])[0]
        except Exception as e:
            print(f"Warning: Could not access {attr_name} from environment: {e}")
            return None
    
    def get_robot():
        """로봇 객체에 접근하는 헬퍼 함수"""
        return get_env_attr('robot')
    
    def get_humans():
        """인간 객체들에 접근하는 헬퍼 함수"""
        return get_env_attr('humans')
    
    for episode in range(total_episodes):
        if phase == 'fixed_scene' and (episode % n_eval_episodes == 0):
            # MapManager 접근 방법 수정
            try:
                if hasattr(env, 'envs'):
                    env.envs[0].MapManager._set_map_next()
                elif hasattr(env, 'venv') and hasattr(env.venv, 'envs'):
                    env.venv.envs[0].MapManager._set_map_next()
                else:
                    # SubprocVecEnv의 경우 메서드 호출
                    env.env_method('_set_map_next', indices=[0])
            except Exception as e:
                print(f"Warning: Could not set next map: {e}")
                
        states = None 
        is_done = False
        if test_case>-1:
            env.set_attr('test_case', test_case , 0)
        else:
            env.set_attr('test_case', episode, 0)

        # 로봇 경로 접근
        robot = get_robot()
        if robot is None:
            print("Warning: Could not access robot object")
            continue
            
        path = robot.path
        diffs = np.diff(path, axis=0)
        distances = np.linalg.norm(diffs, axis=1)
        total_length = np.sum(distances)
        episode_starts = np.ones((env.num_envs,), dtype=bool)
        step_count = 0
        moved_distance = 0.0
        
        # 데이터 저장을 위한 리스트
        step_data = []
        scenario_info = {
            'path': path,
            'start_point': path[0],
            'goal_point': path[-1],
            'robot_radius': robot.radius,
            'human_radii': [human.radius for human in get_humans() or []]
        }
        
        while not is_done:
            step_count += 1
            # t1 = time.time()
            actions, states = model.predict(
                observations,  
                state=states,
                episode_start=episode_starts,
                deterministic=deterministic,
            )        
            # t2 = time.time()
            # print(f"cycle time for predict : {t2 - t1}")

            new_observations, rewards, dones, infos = env.step(actions)
            observations = new_observations
            
            # 로봇 위치 업데이트
            robot = get_robot()
            if robot is not None:
                diff = (robot.px - robot.prev_x, robot.py - robot.prev_y)
                moved_distance += np.linalg.norm(diff)
                
                # 각 스텝의 데이터 저장
                step_info = {
                    'step': step_count,
                    'robot_x': robot.px,
                    'robot_y': robot.py,
                    'robot_theta': robot.theta
                }
                
                # 장애물 정보 저장
                humans = get_humans()
                if humans is not None:
                    for i, human in enumerate(humans):
                        step_info[f'human_{i}_x'] = human.px
                        step_info[f'human_{i}_y'] = human.py
                        step_info[f'human_{i}_theta'] = human.theta
                
                step_data.append(step_info)
            
            if dones:
                is_done = True
                reached_goal = True if isinstance(infos[0]['info']['info'], ReachGoal) else False
                if reached_goal:
                    path_efficiencies.append(moved_distance/total_length)
                    average_speeds.append(moved_distance/(step_count/4))
                    elepsed_time.append(time_per_step*step_count)
                    total_lengths.append(total_length)
                    total_moved_distances.append(moved_distance)
                    reached_goals.append(1)
                else:
                    reached_goals.append(0)
                    path_efficiencies.append(0)
                    average_speeds.append(0)
                    elepsed_time.append(0)
                    total_lengths.append(0)
                    total_moved_distances.append(0)
                
                if save_data:
                    # 스텝 데이터를 DataFrame으로 변환
                    step_df = pd.DataFrame(step_data)
                    
                    info_items = []
                    for k, v in scenario_info.items():
                        if isinstance(v, (np.ndarray, list, tuple)):
                            v = np.array(v).tolist()
                        info_items.append({"key": k, "value": v})
                    info_df = pd.DataFrame(info_items)
                    sheet_name = f'episode_{episode+1}'
                    # Excel 파일에 저장
                    info_df.to_excel(excel_writer, sheet_name=sheet_name, index=False, startrow=0, startcol=0)
                    step_df.to_excel(excel_writer, sheet_name=sheet_name, index=False, startrow=len(info_df)+2, startcol=0)
            
            if callback:
                robot:Robot = get_robot()
                if robot is not None:
                    callback(map_results, phase, infos , is_done)
            if render and phase in ['test', 'val', 'fixed_scene']:
                env.render()

    if writer is not None:
        iter = 0
        for pe, avgs, et, tl, md, rg in zip(path_efficiencies, average_speeds, elepsed_time, total_lengths, total_moved_distances, reached_goals):
            iter += 1
            writer.add_scalar("eval/PathEffiency", pe, iter)
            writer.add_scalar("eval/AverageSpeed", avgs, iter)
            writer.add_scalar("eval/elepsed_time", et, iter)
            writer.add_scalar("eval/total_length", tl, iter)
            writer.add_scalar("eval/total_moved_distance", md, iter)
            writer.add_scalar("eval/reached_goal", rg, iter)
        writer.close()
    
    if save_data:
        excel_writer.close()
        
    env.close()
    del env, model
    dataframe = pd.DataFrame(map_results) 
    dataframe['sum'] = dataframe.sum(axis=1)
    return dataframe




