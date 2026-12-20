import argparse
import json
import os
import warnings

from omegaconf import OmegaConf
from torch.utils.tensorboard import SummaryWriter

from crowd_nav.experiments.model_registry import (
    available_model_names,
    infer_spec_name_from_checkpoint,
    load_algorithm,
    load_checkpoint_metadata,
    load_model_config,
    make_vec_env_for_spec,
    normalize_checkpoint_zip_path,
    resolve_model_spec,
    set_global_seeds,
)
from drl_utils.env_utils.evaluate import callback_with_map, evaluate_policy


def build_test_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_human_list", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--n_eval_episodes", type=int, default=25)
    parser.add_argument("--render", type=int, choices=[0, 1], default=0)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument(
        "--extractor",
        type=str,
        default=None,
        choices=available_model_names(include_aliases=True, include_legacy=False),
    )
    parser.add_argument("--checkpoint_model", type=str, default=None)
    parser.add_argument("--algorithm", type=str, default="PPO")
    parser.add_argument("--autostart", type=int, choices=[0, 1], default=0)
    parser.add_argument("--phase", type=str, default="fixed_scene")
    parser.add_argument("--time_limit", type=int, default=150)
    parser.add_argument("--train_seed", type=int, default=None)
    parser.add_argument("--eval_seed", type=int, default=1)
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="[deprecated] use --eval_seed",
    )
    return parser


def parse_test_args(argv=None):
    return build_test_parser().parse_args(argv)


def get_args(argv=None):
    return parse_test_args(argv)


def resolve_eval_seed(args):
    if args.seed is not None and args.eval_seed != 1:
        raise ValueError("--seed and --eval_seed cannot be used together")
    if args.seed is not None:
        warnings.warn(
            "--seed is deprecated; use --eval_seed instead",
            DeprecationWarning,
            stacklevel=2,
        )
        return args.seed
    return args.eval_seed


def get_latest_model_file():
    model_dir = os.path.join(os.getcwd(), "model_weight")
    zip_files = []
    for root, _dirs, files in os.walk(model_dir):
        for file_name in files:
            if file_name.endswith(".zip"):
                zip_files.append(os.path.join(root, file_name))
    if not zip_files:
        return ""
    return max(zip_files, key=os.path.getctime)


def resolve_model_file(spec, train_seed=None, checkpoint_model=None):
    if checkpoint_model:
        if os.path.exists(checkpoint_model):
            return normalize_checkpoint_zip_path(checkpoint_model)
        if train_seed is None:
            raise ValueError(
                "--checkpoint_model name requires --train_seed unless a full path is provided"
            )
        return normalize_checkpoint_zip_path(
            os.path.join(
                os.getcwd(),
                "model_weight",
                spec.artifact_name,
                "seed_{seed}".format(seed=train_seed),
                "checkpoint",
                checkpoint_model,
            )
        )

    if train_seed is None:
        warnings.warn(
            "--train_seed was not provided. Falling back to latest .zip path inference. "
            "This is for legacy artifacts only.",
            UserWarning,
            stacklevel=2,
        )
        return get_latest_model_file()

    return normalize_checkpoint_zip_path(
        os.path.join(
            os.getcwd(),
            "model_weight",
            spec.artifact_name,
            "seed_{seed}".format(seed=train_seed),
            "Last.zip",
        )
    )


def write_eval_metadata(path, metadata):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as file_obj:
        json.dump(metadata, file_obj, indent=2, sort_keys=True)


def test_at_once(
    *,
    spec,
    phase,
    device,
    config,
    model_file,
    train_seed,
    eval_seed,
    render,
    n_eval_episodes,
    n_human_list,
    time_limit
):
    checkpoint_stem = os.path.splitext(os.path.basename(model_file))[0]
    checkpoint_metadata, checkpoint_metadata_found = load_checkpoint_metadata(model_file)
    effective_train_seed = train_seed
    if effective_train_seed is None and checkpoint_metadata_found:
        effective_train_seed = checkpoint_metadata.get("train_seed")

    test_results_text = ""
    for n_human in n_human_list:
        config.env.human_num = n_human
        vecenv = make_vec_env_for_spec(
            spec,
            config,
            phase=phase,
            n_envs=1,
            seed=eval_seed,
            parallel=False,
        )
        model = load_algorithm(spec, model_file, vecenv, device=device)

        log_dir = os.path.join(
            os.getcwd(),
            "tensorboard_log",
            spec.log_name,
            phase,
            "train_seed_{seed}".format(
                seed=effective_train_seed
                if effective_train_seed is not None
                else "unknown"
            ),
            "eval_seed_{seed}".format(seed=eval_seed),
            "{stem}_{human}_{episodes}epi_{time_limit}s".format(
                stem=checkpoint_stem,
                human=n_human,
                episodes=n_eval_episodes * 4,
                time_limit=time_limit,
            ),
        )
        writer = SummaryWriter(log_dir=log_dir)
        data_folder_name = "{stem}_{human}_{episodes}epi_{time_limit}s".format(
            stem=checkpoint_stem,
            human=n_human,
            episodes=n_eval_episodes * 4,
            time_limit=time_limit,
        )

        eval_results = evaluate_policy(
            model.policy,
            env=vecenv,
            render=render,
            callback=callback_with_map,
            n_eval_episodes=n_eval_episodes,
            phase=phase,
            writer=writer,
            save_data=True,
            data_folder_name=data_folder_name,
            model_name=spec.log_name,
        )

        eval_metadata = {
            "metadata_version": 1,
            "spec_name": spec.name,
            "model_file": model_file,
            "train_seed": effective_train_seed,
            "eval_seed": eval_seed,
            "phase": phase,
            "n_human": n_human,
            "n_eval_episodes": n_eval_episodes,
            "time_limit": time_limit,
            "checkpoint_metadata_found": checkpoint_metadata_found,
        }
        write_eval_metadata(os.path.join(log_dir, "eval.meta.json"), eval_metadata)

        test_results_text += (
            "Evaluation Results : {stem}_{human}, used network {name}\n"
            "used model : {model}\n".format(
                stem=checkpoint_stem,
                human=n_human,
                name=spec.name,
                model=model_file,
            )
        )
        test_results_text += str(eval_results)
        test_results_text += "\n==============================================\n"

    print(test_results_text)


def main(args):
    eval_seed = resolve_eval_seed(args)
    render = bool(args.render)
    autostart = bool(args.autostart)

    if args.extractor is None:
        model_file = get_latest_model_file()
        if model_file == "":
            print("No model file found")
            return
        spec_name = infer_spec_name_from_checkpoint(model_file)
        spec = resolve_model_spec(spec_name)
    else:
        spec = resolve_model_spec(args.extractor)
        model_file = resolve_model_file(
            spec,
            train_seed=args.train_seed,
            checkpoint_model=args.checkpoint_model,
        )

    model_file = normalize_checkpoint_zip_path(model_file)
    if not model_file or not os.path.exists(model_file):
        raise FileNotFoundError("Model file not found: {path}".format(path=model_file))

    metadata, metadata_found = load_checkpoint_metadata(model_file)
    train_seed = args.train_seed
    if train_seed is None and metadata_found:
        train_seed = metadata.get("train_seed")

    if str(args.algorithm).upper() != spec.algorithm_name.upper():
        warnings.warn(
            "Requested algorithm '{requested}' does not match registry algorithm "
            "'{actual}'. Registry algorithm will be used.".format(
                requested=args.algorithm,
                actual=spec.algorithm_name,
            ),
            UserWarning,
            stacklevel=2,
        )

    overrides = {
        "env.human_num": args.n_human_list[0],
        "env.time_limit": args.time_limit,
        "robot.min_goal_dist": 10,
        "robot.max_goal_dist": 15,
    }
    config = load_model_config(spec, seed=eval_seed, overrides=overrides)
    set_global_seeds(eval_seed, device=args.device)

    test_info = (
        "MODEL_NAME : {model_name}, \n"
        "ALGORITHM : {algorithm}, \n"
        "PHASE : {phase}, \n"
        "DEVICE : {device}, \n"
        "render mode : {render}, \n"
        "n_eval_episodes : {episodes}, \n"
        "load model from : {model_file}, \n"
        "train_seed : {train_seed}, \n"
        "eval_seed : {eval_seed}"
    ).format(
        model_name=spec.name,
        algorithm=spec.algorithm_name,
        phase=args.phase,
        device=args.device,
        render=render,
        episodes=args.n_eval_episodes,
        model_file=model_file,
        train_seed=train_seed,
        eval_seed=eval_seed,
    )
    print(test_info)

    if not autostart:
        input_key = input("Press Enter to start...Y/n")
        if input_key == "n":
            print("Test is canceled")
            return

    test_at_once(
        spec=spec,
        phase=args.phase,
        device=args.device,
        config=config,
        model_file=model_file,
        train_seed=train_seed,
        eval_seed=eval_seed,
        render=render,
        n_eval_episodes=args.n_eval_episodes,
        n_human_list=args.n_human_list,
        time_limit=args.time_limit,
    )


if __name__ == "__main__":
    main(parse_test_args())
