from typing import Any, ClassVar, Dict, Optional, Type, TypeVar, Union, List
import warnings, pathlib, io, hydra, os 
import time, sys
import numpy as np
import torch as th
from torch.nn import functional as F
import torch.nn as nn 
from collections import deque
from gymnasium import spaces
from stable_baselines3 import PPO

from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.on_policy_algorithm import OnPolicyAlgorithm
from stable_baselines3.common.policies import ActorCriticCnnPolicy, ActorCriticPolicy, BasePolicy, MultiInputActorCriticPolicy
from stable_baselines3.common.type_aliases import GymEnv, MaybeCallback, Schedule
from stable_baselines3.common.utils import explained_variance, get_schedule_fn, safe_mean, obs_as_tensor
from stable_baselines3.common.vec_env import VecEnv
from stable_baselines3.common.callbacks import BaseCallback

from crowd_sim.utils.info import Collision, Timeout, ReachGoal, Nothing

SelfDMPPO = TypeVar("SelfDMPPO", bound="DMPPO")

class DMPPO(PPO):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ep_result_buffer = deque(maxlen=100)

    def _update_info_buffer(self, infos: List[Dict[str, Any]], dones: Optional[np.ndarray]=None) -> None:
        # print("update info buffer] type info : ", type(infos), infos)
        assert self.ep_info_buffer is not None
        assert self.ep_success_buffer is not None

        if dones is None:
            dones = np.array([False] * len(infos))
        for idx, info in enumerate(infos):
            maybe_info = info.get("info")
            maybe_ep_info = info.get("episode")
            maybe_is_success = info.get("is_success")
            if maybe_ep_info is not None:
                if isinstance(maybe_info.get("info"), Collision):
                    self.ep_result_buffer.extend([1])
                    self.ep_info_buffer.extend([maybe_ep_info])
                elif isinstance(maybe_info.get("info"), Timeout):
                    self.ep_result_buffer.extend([2])
                    self.ep_info_buffer.extend([maybe_ep_info])
                elif isinstance(maybe_info.get("info"), ReachGoal):
                    self.ep_result_buffer.extend([0])
                    self.ep_info_buffer.extend([maybe_ep_info])

            if maybe_is_success is not None and dones[idx]:
                self.ep_success_buffer.append(maybe_is_success)
    
    def learn(
        self: SelfDMPPO,
        total_timesteps: int,
        callback: MaybeCallback = None,
        log_interval: int = 1,
        tb_log_name: str = "DMPPO",
        reset_num_timesteps: bool = True,
        progress_bar: bool = False,
    ) -> SelfDMPPO:
        iteration = 0

        total_timesteps, callback = self._setup_learn(
            total_timesteps,
            callback,
            reset_num_timesteps,
            tb_log_name,
            progress_bar,
        )

        callback.on_training_start(locals(), globals())

        assert self.env is not None

        while self.num_timesteps < total_timesteps:
            self.ep_result_buffer.clear()
            continue_training = self.collect_rollouts(self.env, callback, self.rollout_buffer, n_rollout_steps=self.n_steps)
            
            if not continue_training:
                break

            iteration += 1
            self._update_current_progress_remaining(self.num_timesteps, total_timesteps)

            # Display training info
            if log_interval is not None and iteration % log_interval == 0:
                assert self.ep_info_buffer is not None
                time_elapsed = max((time.time_ns() - self.start_time) / 1e9, sys.float_info.epsilon)
                fps = int((self.num_timesteps - self._num_timesteps_at_start) / time_elapsed)
                self.logger.record("time/iterations", iteration, exclude="tensorboard")
                if len(self.ep_info_buffer) > 0: # and len(self.ep_info_buffer[0]) > 0:
                    self.logger.record("rollout/ep_rew_mean", safe_mean([ep_info["r"] for ep_info in self.ep_info_buffer]))
                    self.logger.record("rollout/ep_len_mean", safe_mean([ep_info["l"] for ep_info in self.ep_info_buffer]))
                self.logger.record("time/fps", fps)
                self.logger.record("time/time_elapsed", int(time_elapsed), exclude="tensorboard")
                self.logger.record("time/total_timesteps", self.num_timesteps, exclude="tensorboard")
                
                if len(self.ep_result_buffer) > 0:
                    info_dicts = {'timeout_rate': self.ep_result_buffer.count(2)/len(self.ep_result_buffer)*100 ,
                                'collision_rate': self.ep_result_buffer.count(1)/len(self.ep_result_buffer)*100 ,
                                'success_rate': self.ep_result_buffer.count(0)/len(self.ep_result_buffer)*100 ,
                                }
                    self.logger.record("train/epi_infos/timeout_rate", info_dicts['timeout_rate'])
                    self.logger.record("train/epi_infos/collision_rate", info_dicts['collision_rate'])
                    self.logger.record("train/epi_infos/success_rate", info_dicts['success_rate'])

                self.logger.dump(step=self.num_timesteps)


            self.train()
            
        callback.on_training_end()

        return self
        
    def train(self) -> None:
        """
        Update policy using the currently gathered rollout buffer.
        """
        # Switch to train mode (this affects batch norm / dropout)
        self.policy.set_training_mode(True)
        # Update optimizer learning rate
        self._update_learning_rate(self.policy.optimizer)
        # Compute current clip range
        clip_range = self.clip_range(self._current_progress_remaining)  # type: ignore[operator]
        # Optional: clip range for the value function
        if self.clip_range_vf is not None:
            clip_range_vf = self.clip_range_vf(self._current_progress_remaining)  # type: ignore[operator]

        entropy_losses = []
        pg_losses, value_losses = [], []
        clip_fractions = []

        continue_training = True
        # train for n_epochs epochs
        for epoch in range(self.n_epochs):
            approx_kl_divs = []
            # Do a complete pass on the rollout buffer
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions
                if isinstance(self.action_space, spaces.Discrete):
                    # Convert discrete action from float to long
                    actions = rollout_data.actions.long().flatten()

                # Re-sample the noise matrix because the log_std has changed
                if self.use_sde:
                    self.policy.reset_noise(self.batch_size)

                values, log_prob, entropy = self.policy.evaluate_actions(rollout_data.observations, actions)
                values = values.flatten()
                # Normalize advantage
                advantages = rollout_data.advantages
                # Normalization does not make sense if mini batchsize == 1, see GH issue #325
                if self.normalize_advantage and len(advantages) > 1:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                # ratio between old and new policy, should be one at the first iteration
                ratio = th.exp(log_prob - rollout_data.old_log_prob)

                # clipped surrogate loss
                policy_loss_1 = advantages * ratio
                policy_loss_2 = advantages * th.clamp(ratio, 1 - clip_range, 1 + clip_range)
                policy_loss = -th.min(policy_loss_1, policy_loss_2).mean()

                # Logging
                pg_losses.append(policy_loss.item())
                clip_fraction = th.mean((th.abs(ratio - 1) > clip_range).float()).item()
                clip_fractions.append(clip_fraction)

                if self.clip_range_vf is None:
                    # No clipping
                    values_pred = values
                else:
                    # Clip the difference between old and new value
                    # NOTE: this depends on the reward scaling
                    values_pred = rollout_data.old_values + th.clamp(
                        values - rollout_data.old_values, -clip_range_vf, clip_range_vf
                    )
                # Value loss using the TD(gae_lambda) target
                value_loss = F.mse_loss(rollout_data.returns, values_pred)
                value_losses.append(value_loss.item())

                # Entropy loss favor exploration
                if entropy is None:
                    # Approximate entropy when no analytical form
                    entropy_loss = -th.mean(-log_prob)
                else:
                    entropy_loss = -th.mean(entropy)

                entropy_losses.append(entropy_loss.item())

                loss = policy_loss + self.ent_coef * entropy_loss + self.vf_coef * value_loss

                # Calculate approximate form of reverse KL Divergence for early stopping
                # see issue #417: https://github.com/DLR-RM/stable-baselines3/issues/417
                # and discussion in PR #419: https://github.com/DLR-RM/stable-baselines3/pull/419
                # and Schulman blog: http://joschu.net/blog/kl-approx.html
                with th.no_grad():
                    log_ratio = log_prob - rollout_data.old_log_prob
                    approx_kl_div = th.mean((th.exp(log_ratio) - 1) - log_ratio).cpu().numpy()
                    approx_kl_divs.append(approx_kl_div)

                if self.target_kl is not None and approx_kl_div > 1.5 * self.target_kl:
                    continue_training = False
                    if self.verbose >= 1:
                        print(f"Early stopping at step {epoch} due to reaching max kl: {approx_kl_div:.2f}")
                    break

                # Optimization step
                self.policy.optimizer.zero_grad()
                loss.backward()
                # Clip grad norm
                th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()

            self._n_updates += 1
            if not continue_training:
                break

        explained_var = explained_variance(self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten())

        # Logs
        self.logger.record("train/entropy_loss", np.mean(entropy_losses))
        self.logger.record("train/policy_gradient_loss", np.mean(pg_losses))
        self.logger.record("train/value_loss", np.mean(value_losses))
        self.logger.record("train/approx_kl", np.mean(approx_kl_divs))
        self.logger.record("train/clip_fraction", np.mean(clip_fractions))
        self.logger.record("train/loss", loss.item())
        self.logger.record("train/explained_variance", explained_var)
        if hasattr(self.policy, "log_std"):
            self.logger.record("train/std", th.exp(self.policy.log_std).mean().item())

        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/clip_range", clip_range)
        if self.clip_range_vf is not None:
            self.logger.record("train/clip_range_vf", clip_range_vf)


    def collect_rollouts(
        self,
        env: VecEnv,
        callback: BaseCallback,
        rollout_buffer: RolloutBuffer,
        n_rollout_steps: int,
    ) -> bool:
        """
        Collect experiences using the current policy and fill a ``RolloutBuffer``.
        The term rollout here refers to the model-free notion and should not
        be used with the concept of rollout used in model-based RL or planning.

        :param env: The training environment
        :param callback: Callback that will be called at each step
            (and at the beginning and end of the rollout)
        :param rollout_buffer: Buffer to fill with rollouts
        :param n_rollout_steps: Number of experiences to collect per environment
        :return: True if function returned with at least `n_rollout_steps`
            collected, False if callback terminated rollout prematurely.
        """
        assert self._last_obs is not None, "No previous observation was provided"
        # Switch to eval mode (this affects batch norm / dropout)
        self.policy.set_training_mode(False)

        n_steps = 0
        rollout_buffer.reset()
        # Sample new weights for the state dependent exploration
        if self.use_sde:
            self.policy.reset_noise(env.num_envs)

        callback.on_rollout_start()

        # 시간 측정을 위한 변수들
        total_policy_time = 0.0
        total_env_step_time = 0.0
        total_buffer_time = 0.0
        total_callback_time = 0.0
        total_info_update_time = 0.0
        total_value_compute_time = 0.0

        while n_steps < n_rollout_steps:
            if self.use_sde and self.sde_sample_freq > 0 and n_steps % self.sde_sample_freq == 0:
                # Sample a new noise matrix
                self.policy.reset_noise(env.num_envs)

            # Policy inference 시간 측정
            policy_start = time.time()
            with th.no_grad():
                # Convert to pytorch tensor or to TensorDict
                obs_tensor = obs_as_tensor(self._last_obs, self.device)
                actions, values, log_probs = self.policy(obs_tensor)
            actions = actions.cpu().numpy()
            policy_end = time.time()
            total_policy_time += policy_end - policy_start

            # Rescale and perform action
            clipped_actions = actions
            # Clip the actions to avoid out of bound error
            if isinstance(self.action_space, spaces.Box):
                clipped_actions = np.clip(actions, self.action_space.low, self.action_space.high)

            # Environment step 시간 측정
            env_start = time.time()
            new_obs, rewards, dones, infos = env.step(clipped_actions)
            env_end = time.time()
            total_env_step_time += env_end - env_start

            self.num_timesteps += env.num_envs

            # Callback 시간 측정
            callback_start = time.time()
            # Give access to local variables
            callback.update_locals(locals())
            if callback.on_step() is False:
                return False
            callback_end = time.time()
            total_callback_time += callback_end - callback_start

            # Info buffer update 시간 측정
            info_start = time.time()
            self._update_info_buffer(infos)
            info_end = time.time()
            total_info_update_time += info_end - info_start

            n_steps += 1

            if isinstance(self.action_space, spaces.Discrete):
                # Reshape in case of discrete action
                actions = actions.reshape(-1, 1)

            # Handle timeout by bootstraping with value function
            # see GitHub issue #633
            for idx, done in enumerate(dones):
                if (
                    done
                    and infos[idx].get("terminal_observation") is not None
                    and infos[idx].get("TimeLimit.truncated", False)
                ):
                    terminal_obs = self.policy.obs_to_tensor(infos[idx]["terminal_observation"])[0]
                    with th.no_grad():
                        terminal_value = self.policy.predict_values(terminal_obs)[0]  # type: ignore[arg-type]
                    rewards[idx] += self.gamma * terminal_value

            # Buffer add 시간 측정
            buffer_start = time.time()
            rollout_buffer.add(
                self._last_obs,  # type: ignore[arg-type]
                actions,
                rewards,
                self._last_episode_starts,  # type: ignore[arg-type]
                values,
                log_probs,
            )
            buffer_end = time.time()
            total_buffer_time += buffer_end - buffer_start

            self._last_obs = new_obs  # type: ignore[assignment]
            self._last_episode_starts = dones

        # Final value computation 시간 측정
        value_start = time.time()
        with th.no_grad():
            # Compute value for the last timestep
            values = self.policy.predict_values(obs_as_tensor(new_obs, self.device))  # type: ignore[arg-type]

        rollout_buffer.compute_returns_and_advantage(last_values=values, dones=dones)
        value_end = time.time()
        total_value_compute_time += value_end - value_start

        callback.on_rollout_end()

        # 시간 측정 결과 출력
        # print(f"[Collect Rollouts] 총 {n_steps} 스텝 수집 완료")
        # print(f"  - Policy inference: {total_policy_time:.4f}s (평균: {total_policy_time/n_steps:.6f}s/step)")
        # print(f"  - Environment step: {total_env_step_time:.4f}s (평균: {total_env_step_time/n_steps:.6f}s/step)")
        # print(f"  - Callback: {total_callback_time:.4f}s (평균: {total_callback_time/n_steps:.6f}s/step)")
        # print(f"  - Info update: {total_info_update_time:.4f}s (평균: {total_info_update_time/n_steps:.6f}s/step)")
        # print(f"  - Buffer add: {total_buffer_time:.4f}s (평균: {total_buffer_time/n_steps:.6f}s/step)")
        # print(f"  - Value compute: {total_value_compute_time:.4f}s")
        # print(f"  - 총 시간: {total_policy_time + total_env_step_time + total_callback_time + total_info_update_time + total_buffer_time + total_value_compute_time:.4f}s")

        return True
