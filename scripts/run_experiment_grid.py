import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime

from crowd_nav.experiments.model_registry import available_model_names


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "eval", "both"], default="both")
    parser.add_argument(
        "--models",
        nargs="+",
        default=available_model_names(include_aliases=False, include_legacy=False),
    )
    parser.add_argument("--train_seeds", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--eval_seeds", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--n_human_list", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--dry_run", type=int, choices=[0, 1], default=1)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--render", type=int, choices=[0, 1], default=0)
    parser.add_argument("--autostart", type=int, choices=[0, 1], default=1)
    parser.add_argument("--n_eval_episodes", type=int, default=25)
    parser.add_argument("--time_limit", type=int, default=150)
    parser.add_argument("--phases", nargs="+", default=["fixed_scene"])
    parser.add_argument(
        "--checkpoint_model",
        type=str,
        default=None,
        help=(
            "Checkpoint name/path passed to test.py. Supports format fields "
            "{model}, {train_seed}, {eval_seed}, and {phase}."
        ),
    )
    parser.add_argument("--total_timesteps", type=int, default=None)
    parser.add_argument("--checkpoint_freq", type=int, default=None)
    parser.add_argument("--eval_freq", type=int, default=None)
    parser.add_argument("--n_train_envs", type=int, default=None)
    parser.add_argument("--n_eval_envs", type=int, default=None)
    parser.add_argument("--n_steps", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    return parser


def build_train_command(args, model, train_seed):
    command = [
        sys.executable,
        "train.py",
        "--extractor",
        model,
        "--seed",
        str(train_seed),
        "--render",
        str(args.render),
    ]
    if args.device:
        command.extend(["--device", args.device])
    if args.total_timesteps is not None:
        command.extend(["--total_timesteps", str(args.total_timesteps)])
    if args.checkpoint_freq is not None:
        command.extend(["--checkpoint_freq", str(args.checkpoint_freq)])
    if args.eval_freq is not None:
        command.extend(["--eval_freq", str(args.eval_freq)])
    if args.n_train_envs is not None:
        command.extend(["--n_train_envs", str(args.n_train_envs)])
    if args.n_eval_envs is not None:
        command.extend(["--n_eval_envs", str(args.n_eval_envs)])
    if args.n_steps is not None:
        command.extend(["--n_steps", str(args.n_steps)])
    if args.batch_size is not None:
        command.extend(["--batch_size", str(args.batch_size)])
    return command


def build_eval_command(args, model, train_seed, eval_seed, phase):
    command = [
        sys.executable,
        "test.py",
        "--extractor",
        model,
        "--train_seed",
        str(train_seed),
        "--eval_seed",
        str(eval_seed),
        "--phase",
        str(phase),
        "--n_eval_episodes",
        str(args.n_eval_episodes),
        "--time_limit",
        str(args.time_limit),
        "--autostart",
        str(args.autostart),
        "--render",
        str(args.render),
        "--n_human_list",
    ]
    command.extend(str(value) for value in args.n_human_list)
    if args.device:
        command.extend(["--device", args.device])
    if args.checkpoint_model:
        checkpoint_model = args.checkpoint_model.format(
            model=model,
            train_seed=train_seed,
            eval_seed=eval_seed,
            phase=phase,
        )
        command.extend(["--checkpoint_model", checkpoint_model])
    return command


def build_manifest_rows(args):
    rows = []
    for model in args.models:
        if args.mode in ("train", "both"):
            for train_seed in args.train_seeds:
                rows.append(
                    {
                        "mode": "train",
                        "model": model,
                        "train_seed": train_seed,
                        "eval_seed": None,
                        "n_human_list": None,
                        "command": build_train_command(args, model, train_seed),
                    }
                )
        if args.mode in ("eval", "both"):
            for train_seed in args.train_seeds:
                for eval_seed in args.eval_seeds:
                    for phase in args.phases:
                        rows.append(
                            {
                                "mode": "eval",
                                "model": model,
                                "train_seed": train_seed,
                                "eval_seed": eval_seed,
                                "phase": phase,
                                "n_human_list": list(args.n_human_list),
                                "command": build_eval_command(
                                    args,
                                    model,
                                    train_seed,
                                    eval_seed,
                                    phase,
                                ),
                            }
                        )
    return rows


def write_manifest(rows):
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = os.path.join(os.getcwd(), "experiment_runs", timestamp)
    os.makedirs(run_dir, exist_ok=True)
    manifest_path = os.path.join(run_dir, "manifest.jsonl")
    with open(manifest_path, "w", encoding="utf-8") as file_obj:
        for row in rows:
            file_obj.write(json.dumps(row, ensure_ascii=True) + "\n")
    return run_dir, manifest_path


def _safe_filename(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")


def log_name_for_row(row, index):
    if row["mode"] == "train":
        parts = [
            f"{index:03d}",
            "train",
            row["model"],
            "train_seed",
            row["train_seed"],
        ]
    else:
        parts = [
            f"{index:03d}",
            "eval",
            row["model"],
            "train_seed",
            row["train_seed"],
            "eval_seed",
            row["eval_seed"],
            row.get("phase", "phase"),
        ]
    return _safe_filename("_".join(str(part) for part in parts)) + ".txt"


def run_and_tee(command, cwd, log_paths):
    process = subprocess.Popen(
        command,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    with open(log_paths["command"], "w", encoding="utf-8") as command_log, open(
        log_paths["run"], "a", encoding="utf-8"
    ) as run_log:
        command_text = " ".join(command)
        header = "\n$ {command}\n".format(command=command_text)
        command_log.write(header)
        run_log.write(header)
        command_log.flush()
        run_log.flush()

        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            command_log.write(line)
            run_log.write(line)
            command_log.flush()
            run_log.flush()

    return_code = process.wait()
    if return_code != 0:
        raise subprocess.CalledProcessError(return_code, command)


def main(argv=None):
    args = build_parser().parse_args(argv)
    rows = build_manifest_rows(args)
    run_dir, manifest_path = write_manifest(rows)
    print("Manifest: {path}".format(path=manifest_path))
    print("Run log: {path}".format(path=os.path.join(run_dir, "run.log")))

    for index, row in enumerate(rows, start=1):
        print(" ".join(row["command"]))
        if not bool(args.dry_run):
            run_and_tee(
                row["command"],
                cwd=os.getcwd(),
                log_paths={
                    "command": os.path.join(run_dir, log_name_for_row(row, index)),
                    "run": os.path.join(run_dir, "run.log"),
                },
            )


if __name__ == "__main__":
    main()
