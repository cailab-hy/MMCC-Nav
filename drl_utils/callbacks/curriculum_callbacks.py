import numpy as np
from typing import List
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv
from drl_utils.env_utils.evaluate import evaluate_policy, callback_with_map
from drl_utils.env_utils.make_env import DummyVecEnv

def get_env_attr(env, attr_name: str, index: int = 0):
    try:
        if hasattr(env, 'envs'):
            return getattr(env.envs[index], attr_name)
        elif hasattr(env, 'venv') and hasattr(env.venv, 'envs'):
            return getattr(env.venv.envs[index], attr_name)
        else:
            return env.get_attr(attr_name, [index])[0]
    except Exception as e:
        print(f"Warning: Could not access {attr_name} from environment: {e}")
        return None
    
def get_robot(env):
    return get_env_attr(env, 'robot')

def get_humans(env):
    return get_env_attr(env, 'humans')

class CurriculumCallback(BaseCallback):
    def __init__(
        self, 
        eval_env, 
        new_env_fn, 
        train_env,
        writer,
        env_fn_args : dict,
        eval_freq : int=10_000,
        success_threshold_rate : float=80.0, 
        min_eval_nums : int=10,
        max_eval_nums : int=100,
        stage_idx : int=-1,
        stage : List[dict]=[{"human":{"human_num":2}},
                      {"human":{"human_num":4}}],
        verbose=0,
        render=False):
        super(CurriculumCallback, self).__init__(verbose)
        self.eval_env = eval_env
        self.train_env = train_env
        self.writer = writer
        self.env_fn_args = env_fn_args
        self.success_threshold_rate = success_threshold_rate
        self.min_eval_nums = min_eval_nums
        self.max_eval_nums = max_eval_nums
        self.new_env_fn = new_env_fn  # 복잡한 환경을 정의하는 함수
        self.evaluations = []
        self.eval_freq = eval_freq
        self.new_stage = False
        self.current_human_num = None
        self.stage_idx = stage_idx
        self.stage = stage
        self._is_last_stage = self.is_last_stage()
        self.render = render

    def is_last_stage(self):
        self._is_last_stage = (self.stage_idx == (len(self.stage)-1) )
        return self._is_last_stage

    def _make_next_env_conf(self):
        if self.is_last_stage():
            return
        self.stage_idx += 1
        key = list(self.stage[self.stage_idx])[0]
        value = self.stage[self.stage_idx][key]
        if key == "distance":
            new_config = self.env_fn_args['new_config']
            new_config.robot.min_goal_dist = value['min_goal_dist']
            new_config.robot.max_goal_dist = value['max_goal_dist']
            print("[CurriculumCallback] set min,max goal dist : ", new_config.robot.min_goal_dist, new_config.robot.max_goal_dist)
            
            # VecEnv 타입에 관계없이 set_goal_distance 호출
            try:
                if hasattr(self.train_env, 'envs'):
                    # DummyVecEnv
                    for t_env in self.train_env.envs:
                        t_env.unwrapped.set_goal_distance(new_config)
                elif hasattr(self.train_env, 'venv') and hasattr(self.train_env.venv, 'envs'):
                    # VecNormalize 래퍼가 있는 경우
                    for t_env in self.train_env.venv.envs:
                        t_env.unwrapped.set_goal_distance(new_config)
                else:
                    # SubprocVecEnv의 경우
                    self.train_env.env_method('set_goal_distance', new_config)
            except Exception as e:
                print(f"Warning: Could not set goal distance for train_env: {e}")
            
            self.new_stage = True
            
            # eval_env도 동일하게 처리
            try:
                if hasattr(self.eval_env, 'envs'):
                    for e_env in self.eval_env.envs:
                        e_env.unwrapped.set_goal_distance(new_config)
                elif hasattr(self.eval_env, 'venv') and hasattr(self.eval_env.venv, 'envs'):
                    for e_env in self.eval_env.venv.envs:
                        e_env.unwrapped.set_goal_distance(new_config)
                else:
                    self.eval_env.env_method('set_goal_distance', new_config)
            except Exception as e:
                print(f"Warning: Could not set goal distance for eval_env: {e}")
                
        elif key == "human":
            if self.current_human_num is None:
                self.current_human_num = self.env_fn_args['new_config'].env.human_num
            self.current_human_num = value['human_num']
            new_config = self.env_fn_args['new_config']
            new_config.env.human_num = self.current_human_num
            print("[CurriculumCallback] set human num : ", new_config.env.human_num)
            
            # VecEnv 타입에 관계없이 set_humans 호출
            try:
                if hasattr(self.train_env, 'envs'):
                    # DummyVecEnv
                    for t_env in self.train_env.envs:
                        t_env.unwrapped.set_humans(new_config)
                elif hasattr(self.train_env, 'venv') and hasattr(self.train_env.venv, 'envs'):
                    # VecNormalize 래퍼가 있는 경우
                    for t_env in self.train_env.venv.envs:
                        t_env.unwrapped.set_humans(new_config)
                else:
                    # SubprocVecEnv의 경우
                    self.train_env.env_method('set_humans', new_config)
            except Exception as e:
                print(f"Warning: Could not set humans for train_env: {e}")
            
            self.new_stage = True
            
            # eval_env도 동일하게 처리 (set_goal_distance가 아닌 set_humans로 수정)
            try:
                if hasattr(self.eval_env, 'envs'):
                    for e_env in self.eval_env.envs:
                        e_env.unwrapped.set_humans(new_config)
                elif hasattr(self.eval_env, 'venv') and hasattr(self.eval_env.venv, 'envs'):
                    for e_env in self.eval_env.venv.envs:
                        e_env.unwrapped.set_humans(new_config)
                else:
                    self.eval_env.env_method('set_humans', new_config)
            except Exception as e:
                print(f"Warning: Could not set humans for eval_env: {e}")
        
        # 환경 리셋
        try:
            self.train_env.reset()
            self.eval_env.reset()
        except Exception as e:
            print(f"Warning: Could not reset environments: {e}")

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq == 0:
            eval_ep_count = 0
            results = 0
            rate = 0.0
            while eval_ep_count < self.max_eval_nums:
                is_done = False        
                episode_starts = np.ones((self.eval_env.num_envs,), dtype=bool)
                states = None 
                observations = self.eval_env.reset()

                eval_results = evaluate_policy(
                    model = self.model.policy, 
                    env = self.eval_env, 
                    render = self.render, 
                    callback = callback_with_map, 
                    n_eval_episodes = self.min_eval_nums,
                    phase = "test",
                    writer = self.writer,
                    n_calls = self.n_calls
                )
                results += eval_results['sum']['ReachGoal']
                eval_ep_count += self.min_eval_nums

                if eval_ep_count % self.min_eval_nums == 0:
                    rate = (results / eval_ep_count) * 100.0
                    if rate < self.success_threshold_rate:
                        break
            if rate >= self.success_threshold_rate and not self.is_last_stage():
                self._make_next_env_conf()
            print("[%d][CurriculumCallback] current rate : "%self.num_timesteps, rate, "(%d/%d)"%(results, eval_ep_count), ", current stage : ", self.stage_idx)
        return True