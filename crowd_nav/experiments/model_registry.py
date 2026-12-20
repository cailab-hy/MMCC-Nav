import hashlib
import json
import os
import random
import subprocess
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

import crowd_sim  # noqa: F401
import numpy as np
import torch as th
from gymnasium import spaces
from omegaconf import OmegaConf

from crowd_sim.utils.robot import Robot
from drl_utils.algorithms.custom_ppo.custom_ppo import DMPPO
from drl_utils.algorithms.extractors.journal_extractor import (
    MMCC,
    MMCC_A,
    MMVC,
    MMVC_A,
    RLNav,
    RLNavOrigin,
)
from drl_utils.env_utils.make_env import make_vec_env


@dataclass(frozen=True)
class BoxObsSchema:
    channel_source: str = "config.robot.occ.layers"
    map_size_source: str = "config.robot.occ.map_size"


@dataclass(frozen=True)
class DictObsSchema:
    keys: Dict[str, Tuple[int, ...]]


@dataclass(frozen=True)
class MultiDiscreteActionSchema:
    nvec: Tuple[int, ...]


@dataclass(frozen=True)
class ModelSpec:
    name: str
    aliases: Tuple[str, ...]
    config_path: str
    extractor_class: type
    policy_name: str
    observation_schema: Union[BoxObsSchema, DictObsSchema]
    action_schema: Optional[MultiDiscreteActionSchema]
    artifact_name: str
    log_name: str
    fairness_group: str
    algorithm_name: str = "PPO"
    supports_training: bool = True
    supports_testing: bool = True
    legacy: bool = False


class LegacyModelError(ValueError):
    """Raised when a quarantined legacy model is requested through active flows."""


SPECS = {
    "RLNav": ModelSpec(
        name="RLNav",
        aliases=(),
        config_path="crowd_nav/configs/rlnav_config.yaml",
        extractor_class=RLNav,
        policy_name="MultiInputPolicy",
        observation_schema=DictObsSchema(
            keys={
                "costmap": (1, 60, 60),
                "rlnav_infos": (27,),
            }
        ),
        action_schema=MultiDiscreteActionSchema((3, 3)),
        artifact_name="RLNav",
        log_name="RLNav",
        fairness_group="baseline_rlnav",
    ),
    "MMVC": ModelSpec(
        name="MMVC",
        aliases=(),
        config_path="crowd_nav/configs/collision_avoidance_datamap_config.yaml",
        extractor_class=MMVC,
        policy_name="CnnPolicy",
        observation_schema=BoxObsSchema(),
        action_schema=MultiDiscreteActionSchema((3, 3)),
        artifact_name="MMVC",
        log_name="MMVC",
        fairness_group="datamap_base",
    ),
    "MMVC_A": ModelSpec(
        name="MMVC_A",
        aliases=("MMVC-A",),
        config_path="crowd_nav/configs/advanced_collision_avoidance_datamap_config.yaml",
        extractor_class=MMVC_A,
        policy_name="CnnPolicy",
        observation_schema=BoxObsSchema(),
        action_schema=MultiDiscreteActionSchema((3, 3)),
        artifact_name="MMVC_A",
        log_name="MMVC_A",
        fairness_group="datamap_temporal_lidar_control",
    ),
    "MMCC": ModelSpec(
        name="MMCC",
        aliases=(),
        config_path="crowd_nav/configs/collision_avoidance_datamap_config.yaml",
        extractor_class=MMCC,
        policy_name="CnnPolicy",
        observation_schema=BoxObsSchema(),
        action_schema=MultiDiscreteActionSchema((3, 3)),
        artifact_name="MMCC",
        log_name="MMCC",
        fairness_group="datamap_base",
    ),
    "MMCC_A": ModelSpec(
        name="MMCC_A",
        aliases=("MMCC-A",),
        config_path="crowd_nav/configs/advanced_collision_avoidance_datamap_config.yaml",
        extractor_class=MMCC_A,
        policy_name="CnnPolicy",
        observation_schema=BoxObsSchema(),
        action_schema=MultiDiscreteActionSchema((3, 3)),
        artifact_name="MMCC_A",
        log_name="MMCC_A",
        fairness_group="datamap_temporal_lidar_asymmetric",
    ),
}

LEGACY_SPECS = {
    "RLNavOrigin": ModelSpec(
        name="RLNavOrigin",
        aliases=(),
        config_path="crowd_nav/configs/rlnav_origin_config.yaml",
        extractor_class=RLNavOrigin,
        policy_name="MultiInputPolicy",
        observation_schema=DictObsSchema(
            keys={
                "costmap": (3, 60, 60),
                "rlnav_infos": (4,),
            }
        ),
        action_schema=None,
        artifact_name="RLNavOrigin",
        log_name="RLNavOrigin",
        fairness_group="legacy",
        legacy=True,
        supports_training=False,
        supports_testing=False,
    ),
}

TRAINING_HYPERPARAMETERS = {
    "learning_rate": 1e-4,
    "n_steps": 512,
    "batch_size": 128,
    "ent_coef": 0.001,
}


def _all_specs(include_legacy):
    specs = dict(SPECS)
    if include_legacy:
        specs.update(LEGACY_SPECS)
    return specs


def available_model_names(include_aliases=True, include_legacy=False):
    names = []
    for spec in _all_specs(include_legacy).values():
        names.append(spec.name)
        if include_aliases:
            names.extend(spec.aliases)
    return names


def resolve_model_spec(name, include_legacy=False):
    if not name:
        raise ValueError("Model name must be provided")

    all_specs = _all_specs(include_legacy=True)
    for spec in all_specs.values():
        if name == spec.name or name in spec.aliases:
            if spec.legacy and not include_legacy:
                raise LegacyModelError(
                    "Legacy model '{name}' is quarantined from active CLI choices".format(
                        name=spec.name
                    )
                )
            return spec
    raise ValueError("Unknown model name: {name}".format(name=name))


def load_model_config(spec, seed=None, overrides=None):
    config_path = os.path.join(os.getcwd(), spec.config_path)
    config = OmegaConf.load(config_path)
    if seed is not None:
        config.seed = int(seed)
    for key, value in (overrides or {}).items():
        OmegaConf.update(config, key, value, merge=False)
    return config


def set_global_seeds(seed, device=None):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    th.manual_seed(seed)
    if th.cuda.is_available():
        th.cuda.manual_seed(seed)
        th.cuda.manual_seed_all(seed)
    if hasattr(th.backends, "mps") and th.backends.mps.is_available():
        if hasattr(th, "mps") and hasattr(th.mps, "manual_seed"):
            th.mps.manual_seed(seed)


def make_env_kwargs(config, phase):
    return {
        "phase": phase,
        "map_size": int(config.robot.occ.map_size),
        "num_channels": len(list(config.robot.occ.layers)),
    }


def validate_spec_env(spec, vecenv, config):
    if spec.action_schema is None:
        raise ValueError(
            "Spec '{name}' does not define an active action schema".format(name=spec.name)
        )

    action_space = vecenv.action_space
    if not isinstance(action_space, spaces.MultiDiscrete):
        raise ValueError(
            "Model '{name}' expected MultiDiscrete action space but got {actual}".format(
                name=spec.name,
                actual=type(action_space).__name__,
            )
        )
    actual_nvec = tuple(int(x) for x in action_space.nvec.tolist())
    if actual_nvec != spec.action_schema.nvec:
        raise ValueError(
            "Model '{name}' expected action nvec {expected} but got {actual}".format(
                name=spec.name,
                expected=spec.action_schema.nvec,
                actual=actual_nvec,
            )
        )

    layers = list(config.robot.occ.layers)
    for layer in layers:
        method_name = "_update_{layer}_occ".format(layer=layer)
        if not hasattr(Robot, method_name):
            raise ValueError(
                "Model '{name}' config layer '{layer}' is missing Robot.{method}".format(
                    name=spec.name,
                    layer=layer,
                    method=method_name,
                )
            )

    observation_space = vecenv.observation_space
    schema = spec.observation_schema
    if isinstance(schema, BoxObsSchema):
        if not isinstance(observation_space, spaces.Box):
            raise ValueError(
                "Model '{name}' expected Box observation space but got {actual}".format(
                    name=spec.name,
                    actual=type(observation_space).__name__,
                )
            )
        expected_shape = (
            len(layers),
            int(config.robot.occ.map_size),
            int(config.robot.occ.map_size),
        )
        actual_shape = tuple(int(x) for x in observation_space.shape)
        if actual_shape != expected_shape:
            raise ValueError(
                "Model '{name}' expected observation shape {expected} but got {actual}; "
                "config layers={layers}".format(
                    name=spec.name,
                    expected=expected_shape,
                    actual=actual_shape,
                    layers=layers,
                )
            )
        return

    if not isinstance(observation_space, spaces.Dict):
        raise ValueError(
            "Model '{name}' expected Dict observation space but got {actual}".format(
                name=spec.name,
                actual=type(observation_space).__name__,
            )
        )
    actual_keys = set(observation_space.spaces.keys())
    expected_keys = set(schema.keys.keys())
    if actual_keys != expected_keys:
        raise ValueError(
            "Model '{name}' expected observation keys {expected} but got {actual}".format(
                name=spec.name,
                expected=sorted(expected_keys),
                actual=sorted(actual_keys),
            )
        )
    for key, expected_shape in schema.keys.items():
        actual_shape = tuple(int(x) for x in observation_space.spaces[key].shape)
        if actual_shape != expected_shape:
            raise ValueError(
                "Model '{name}' expected observation shape for '{key}' to be {expected} "
                "but got {actual}".format(
                    name=spec.name,
                    key=key,
                    expected=expected_shape,
                    actual=actual_shape,
                )
            )


def make_vec_env_for_spec(spec, config, phase, n_envs, seed, parallel=False):
    rng = np.random.default_rng(int(seed))
    vecenv = make_vec_env(
        env_name=config.env.env_name,
        n_envs=int(n_envs),
        rng=rng,
        parallel=parallel,
        max_episode_steps=int(config.env.time_limit / config.env.time_step),
        config=config,
        phase=phase,
        env_make_kwargs=make_env_kwargs(config, phase=phase),
    )
    validate_spec_env(spec, vecenv, config)
    return vecenv


def make_policy_kwargs(spec):
    return {
        "features_extractor_class": spec.extractor_class,
        "net_arch": {
            "pi": [128, 128],
            "vf": [128, 128],
        },
        "optimizer_class": th.optim.AdamW,
        "share_features_extractor": True,
    }


def make_algorithm(
    spec,
    env,
    tensorboard_log,
    device,
    seed,
    n_steps=None,
    batch_size=None,
):
    return DMPPO(
        policy=spec.policy_name,
        policy_kwargs=make_policy_kwargs(spec),
        env=env,
        learning_rate=TRAINING_HYPERPARAMETERS["learning_rate"],
        n_steps=n_steps or TRAINING_HYPERPARAMETERS["n_steps"],
        batch_size=batch_size or TRAINING_HYPERPARAMETERS["batch_size"],
        ent_coef=TRAINING_HYPERPARAMETERS["ent_coef"],
        tensorboard_log=tensorboard_log,
        device=device,
        seed=int(seed),
    )


def sidecar_path_for_zip(zip_path):
    stem, _ = os.path.splitext(zip_path)
    return stem + ".meta.json"


def write_checkpoint_metadata(zip_path, metadata):
    sidecar_path = sidecar_path_for_zip(zip_path)
    os.makedirs(os.path.dirname(sidecar_path), exist_ok=True)
    with open(sidecar_path, "w", encoding="utf-8") as file_obj:
        json.dump(metadata, file_obj, indent=2, sort_keys=True)


def load_checkpoint_metadata(zip_path):
    sidecar_path = sidecar_path_for_zip(zip_path)
    if not os.path.exists(sidecar_path):
        return None, False
    with open(sidecar_path, "r", encoding="utf-8") as file_obj:
        return json.load(file_obj), True


def normalize_checkpoint_zip_path(path):
    if path.endswith(".zip"):
        return path
    return path + ".zip"


def _schema_metadata(schema):
    if isinstance(schema, BoxObsSchema):
        return {
            "type": "BoxObsSchema",
            "channel_source": schema.channel_source,
            "map_size_source": schema.map_size_source,
        }
    return {
        "type": "DictObsSchema",
        "keys": {key: list(value) for key, value in schema.keys.items()},
    }


def _action_schema_metadata(action_schema):
    if action_schema is None:
        return None
    return {
        "type": "MultiDiscrete",
        "nvec": list(action_schema.nvec),
    }


def _config_hash(config):
    payload = OmegaConf.to_yaml(config, resolve=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _git_commit_or_none():
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=os.getcwd(),
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        return None
    return completed.stdout.strip() or None


def build_training_metadata(spec, config, train_seed, args, num_timesteps):
    hyperparameters = dict(TRAINING_HYPERPARAMETERS)
    if getattr(args, "n_steps", None) is not None:
        hyperparameters["n_steps"] = int(args.n_steps)
    if getattr(args, "batch_size", None) is not None:
        hyperparameters["batch_size"] = int(args.batch_size)

    return {
        "metadata_version": 1,
        "spec_name": spec.name,
        "requested_name": getattr(args, "extractor", spec.name),
        "aliases": list(spec.aliases),
        "config_path": spec.config_path,
        "config_hash": _config_hash(config),
        "observation_schema": _schema_metadata(spec.observation_schema),
        "action_schema": _action_schema_metadata(spec.action_schema),
        "algorithm": spec.algorithm_name,
        "sb3_policy": spec.policy_name,
        "extractor_class": spec.extractor_class.__name__,
        "hyperparameters": hyperparameters,
        "train_seed": int(train_seed),
        "eval_seed": None,
        "seed_role": "train",
        "num_timesteps": None if num_timesteps is None else int(num_timesteps),
        "artifact_name": spec.artifact_name,
        "fairness_group": spec.fairness_group,
        "git_commit": _git_commit_or_none(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def assert_metadata_matches_spec(metadata, spec):
    metadata_spec = metadata.get("spec_name")
    if metadata_spec != spec.name:
        raise ValueError(
            "Checkpoint was trained as '{trained}' but requested spec is '{requested}'. "
            "Use --extractor {trained} or provide the correct checkpoint.".format(
                trained=metadata_spec,
                requested=spec.name,
            )
        )


def warn_legacy_checkpoint_fallback(zip_path, spec):
    warnings.warn(
        "No sidecar metadata found for {zip_path}. Assuming spec='{spec}' based on path inference. "
        "Re-save with current pipeline to generate metadata.".format(
            zip_path=zip_path,
            spec=spec.name,
        ),
        UserWarning,
        stacklevel=2,
    )


def infer_spec_name_from_checkpoint(model_file):
    model_file = normalize_checkpoint_zip_path(model_file)
    metadata, found = load_checkpoint_metadata(model_file)
    if found:
        spec_name = metadata.get("spec_name")
        resolve_model_spec(spec_name, include_legacy=False)
        return spec_name

    parts = os.path.normpath(model_file).split(os.sep)
    if "model_weight" in parts:
        idx = parts.index("model_weight")
        if idx + 1 < len(parts):
            candidate = parts[idx + 1]
            if candidate in SPECS:
                return candidate

    for candidate in reversed(parts):
        if candidate in SPECS:
            return candidate

    raise ValueError(
        "Unable to infer active spec name from checkpoint path: {path}".format(
            path=model_file
        )
    )


def load_algorithm(spec, model_file, env, device):
    model_file = normalize_checkpoint_zip_path(model_file)
    metadata, found = load_checkpoint_metadata(model_file)
    if found:
        assert_metadata_matches_spec(metadata, spec)
    else:
        warn_legacy_checkpoint_fallback(model_file, spec)
    return DMPPO.load(model_file, env=env, device=device)
