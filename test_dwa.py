import argparse
import random

import numpy as np
import torch
from omegaconf import OmegaConf

import crowd_sim  # noqa: F401 - registers the Gym environments
from drl_utils.env_utils.evaluate import callback_with_map, evaluate_policy
from drl_utils.env_utils.make_env import make_vec_env


class DWAEnvironmentPolicy:
    """Minimal predictor; DWASim computes and applies the actual DWA action."""

    def predict(self, observations, state=None, episode_start=None, deterministic=True):
        del observations, episode_start, deterministic
        return np.zeros((1, 2), dtype=np.int64), state


def set_global_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate the classical DWA policy")
    parser.add_argument("--config", default="crowd_nav/configs/dwa_config.yaml")
    parser.add_argument("--eval_seeds", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--phases", nargs="+", default=["fixed_scene"])
    parser.add_argument("--n_human_list", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--n_eval_episodes", type=int, default=25)
    parser.add_argument("--time_limit", type=int, default=150)
    parser.add_argument("--render", type=int, choices=[0, 1], default=0)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def make_dwa_env(config, phase, seed):
    rng = np.random.default_rng(seed)
    return make_vec_env(
        env_name=config.env.env_name,
        n_envs=1,
        rng=rng,
        parallel=False,
        max_episode_steps=int(config.env.time_limit / config.env.time_step),
        config=config,
        phase=phase,
        env_make_kwargs={
            "phase": phase,
            "map_size": int(config.robot.occ.map_size),
            "num_channels": len(list(config.robot.occ.layers)),
        },
    )


def main():
    args = parse_args()
    for eval_seed in args.eval_seeds:
        for phase in args.phases:
            for n_human in args.n_human_list:
                config = OmegaConf.load(args.config)
                config.seed = eval_seed
                config.env.human_num = n_human
                config.env.time_limit = args.time_limit
                config.robot.min_goal_dist = 10
                config.robot.max_goal_dist = 15
                set_global_seeds(eval_seed)

                print(
                    "DWA evaluation: phase={phase}, eval_seed={seed}, "
                    "humans={humans}, episodes={episodes}".format(
                        phase=phase,
                        seed=eval_seed,
                        humans=n_human,
                        episodes=args.n_eval_episodes,
                    )
                )
                env = make_dwa_env(config, phase, eval_seed)
                result = evaluate_policy(
                    DWAEnvironmentPolicy(),
                    env=env,
                    render=bool(args.render),
                    callback=callback_with_map,
                    n_eval_episodes=args.n_eval_episodes,
                    phase=phase,
                    save_data=False,
                    model_name="DWA",
                )
                print(result)


if __name__ == "__main__":
    main()
