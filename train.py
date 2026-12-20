import argparse
import os

import torch as th
from drl_utils.algorithms.extractors.journal_extractor import (
    MMCC,
    MMCC_A,
    MMVC,
    MMVC_A,
    RLNav,
    RLNavOrigin,
)
from drl_utils.callbacks.curriculum_callbacks import CurriculumCallback
from drl_utils.callbacks.metadata_callbacks import MetadataCheckpointCallback
from stable_baselines3.common.callbacks import CallbackList
from torch.utils.tensorboard import SummaryWriter

from crowd_nav.experiments.model_registry import (
    available_model_names,
    build_training_metadata,
    load_model_config,
    make_algorithm,
    make_env_kwargs,
    make_vec_env_for_spec,
    resolve_model_spec,
    set_global_seeds,
    write_checkpoint_metadata,
)


def build_train_parser():
    parser = argparse.ArgumentParser(description="Train model with specific extractor")
    parser.add_argument(
        "--extractor",
        type=str,
        default="RLNav",
        choices=available_model_names(include_aliases=True, include_legacy=False),
        help="Choose the extractor to use",
    )
    parser.add_argument(
        "--stage_idx",
        type=int,
        default=-1,
        help="Choose the curriculum stage to use",
    )
    parser.add_argument(
        "--success_threshold_rate",
        type=float,
        default=80.0,
        help="Success threshold percentage for curriculum progression",
    )
    parser.add_argument(
        "--n_train_envs",
        type=int,
        default=10,
        help="Number of training environments",
    )
    parser.add_argument(
        "--n_eval_envs",
        type=int,
        default=1,
        help="Number of evaluation environments",
    )
    parser.add_argument(
        "--render",
        type=int,
        choices=[0, 1],
        default=0,
        help="Render environment during evaluation callbacks",
    )
    parser.add_argument(
        "--total_timesteps",
        type=int,
        default=3_000_000,
        help="Total timesteps",
    )
    parser.add_argument(
        "--checkpoint_freq",
        type=int,
        default=250_000,
        help="Base checkpoint frequency in timesteps before dividing by n_train_envs",
    )
    parser.add_argument(
        "--eval_freq",
        type=int,
        default=250_000,
        help="Base curriculum evaluation frequency in timesteps before dividing by n_train_envs",
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument(
        "--n_steps",
        type=int,
        default=None,
        help="Override PPO rollout steps; useful for short smoke runs",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Override PPO batch size; useful for short smoke runs",
    )
    parser.add_argument("--dry_run", type=int, choices=[0, 1], default=0)
    return parser


def parse_train_args(argv=None):
    return build_train_parser().parse_args(argv)


def parse_args(argv=None):
    return parse_train_args(argv)


def default_stage():
    return [
        {"human": {"human_num": 1}},
        {"human": {"human_num": 2}},
        {"human": {"human_num": 4}},
    ]


def dynamic_env_fn(spec, n_envs, new_config):
    return make_vec_env_for_spec(
        spec,
        new_config,
        phase="train",
        n_envs=n_envs,
        seed=int(new_config.seed),
        parallel=False,
    )


def main(args):
    spec = resolve_model_spec(args.extractor)
    config = load_model_config(spec, seed=args.seed)
    set_global_seeds(args.seed, device=args.device)

    vecenv = make_vec_env_for_spec(
        spec,
        config,
        phase="train",
        n_envs=args.n_train_envs,
        seed=args.seed,
        parallel=False,
    )
    eval_env = make_vec_env_for_spec(
        spec,
        config,
        phase="test",
        n_envs=args.n_eval_envs,
        seed=args.seed,
        parallel=False,
    )

    log_dir = os.path.join(
        os.getcwd(),
        "tensorboard_log",
        "train",
        spec.log_name,
        "seed_{seed}".format(seed=args.seed),
    )
    writer = SummaryWriter(log_dir=log_dir)
    render = bool(args.render)

    env_fn_args = {
        "n_envs": 1,
        "new_config": config,
        "env_kwargs": make_env_kwargs(config, phase="train"),
    }

    def metadata_builder(num_timesteps):
        return build_training_metadata(
            spec=spec,
            config=config,
            train_seed=args.seed,
            args=args,
            num_timesteps=num_timesteps,
        )

    checkpoint_dir = os.path.join(
        os.getcwd(),
        "model_weight",
        spec.artifact_name,
        "seed_{seed}".format(seed=args.seed),
        "checkpoint",
    )
    checkpoint_freq = max(1, int(args.checkpoint_freq / args.n_train_envs))
    eval_freq = max(1, int(args.eval_freq / args.n_train_envs))
    callback_list = CallbackList(
        [
            MetadataCheckpointCallback(
                save_freq=checkpoint_freq,
                save_path=checkpoint_dir,
                name_prefix=spec.artifact_name,
                metadata_builder=metadata_builder,
                verbose=2,
            ),
            CurriculumCallback(
                eval_env,
                lambda n_envs, new_config, _env_kwargs: dynamic_env_fn(
                    spec, n_envs, new_config
                ),
                vecenv,
                writer,
                env_fn_args,
                eval_freq=eval_freq,
                success_threshold_rate=args.success_threshold_rate,
                min_eval_nums=10,
                max_eval_nums=50,
                stage_idx=args.stage_idx,
                stage=default_stage(),
                verbose=0,
                render=render,
            ),
        ]
    )

    model = make_algorithm(
        spec,
        vecenv,
        tensorboard_log=log_dir,
        device=args.device,
        seed=args.seed,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
    )

    if bool(args.dry_run):
        print(
            "Dry run complete for {name} seed {seed}".format(
                name=spec.name,
                seed=args.seed,
            )
        )
        writer.close()
        eval_env.close()
        vecenv.close()
        del model
        return

    model.learn(
        total_timesteps=args.total_timesteps,
        callback=callback_list,
        tb_log_name=spec.log_name,
        progress_bar=True,
    )

    last_dir = os.path.join(
        os.getcwd(),
        "model_weight",
        spec.artifact_name,
        "seed_{seed}".format(seed=args.seed),
    )
    os.makedirs(last_dir, exist_ok=True)
    last_path = os.path.join(last_dir, "Last")
    model.save(path=last_path, exclude=["env"])
    write_checkpoint_metadata(last_path + ".zip", metadata_builder(model.num_timesteps))

    writer.close()
    eval_env.close()
    vecenv.close()
    del model


if __name__ == "__main__":
    parsed_args = parse_train_args()
    print(parsed_args)
    main(parsed_args)
