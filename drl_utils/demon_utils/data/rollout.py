"""
mimic imitation rollout
"""
import warnings
import os
import glob
import dataclasses
import datasets
import jsonpickle
import logging
import numpy as np
from gymnasium import spaces
from tqdm import tqdm
from stable_baselines3.common.vec_env import VecEnv
from typing import  (
Any, 
Dict, 
Iterable, 
Sequence, 
cast, 
Optional,
List,
Mapping,
Union
)
from imitation.util import util
from imitation.data import types
from imitation.data.types import AnyPath, Trajectory, TrajectoryWithRew
from imitation.data.huggingface_utils import TrajectoryDatasetSequence
from imitation.data.rollout import (
AnyPolicy, 
GenTrajTerminationFn,
unwrap_traj,
rollout_stats,
TrajectoryAccumulator,
policy_to_callable,
)
from crowd_sim.utils.info import * 
from drl_utils.demon_utils.data.types import CustomTrajectoryDatasetSequence
from drl_utils.demon_utils.episode_server import DemonServer

def generate_trajectories(
    policy: AnyPolicy,
    venv: VecEnv,
    sample_until: GenTrajTerminationFn,
    rng: np.random.Generator,
    render_mode: bool = False,
    accept_False_Done : bool = False ,
    epi_done_server: Union[DemonServer, None] = None,
    *,
    deterministic_policy: bool = False,
) -> Sequence[types.TrajectoryWithRew]:
    get_actions = policy_to_callable(policy, venv, deterministic_policy)
    trajectories = []
    trajectories_accum = TrajectoryAccumulator()
    obs = venv.reset()
    
    assert isinstance(
        obs,
        (np.ndarray, dict),
    ), "Tuple observations are not supported."
    wrapped_obs = types.maybe_wrap_in_dictobs(obs)

    for env_idx, ob in enumerate(wrapped_obs):
        trajectories_accum.add_step(dict(obs=ob), env_idx)

    active = np.ones(venv.num_envs, dtype=bool)
    state = None
    dones = np.zeros(venv.num_envs, dtype=bool)
    n_steps = 0
    
    while np.any(active):
        n_steps += 1
        acts, state = get_actions(obs, state, dones)
        obs, rews, dones, infos = venv.step(acts)
        if render_mode:
            venv.render()
        assert isinstance(
            obs,
            (np.ndarray, dict),
        ), "Tuple observations are not supported."
        wrapped_obs = types.maybe_wrap_in_dictobs(obs)
        dones &= active
        new_trajs = trajectories_accum.add_steps_and_auto_finish(
            acts,
            wrapped_obs,
            rews,
            dones,
            infos,
        )
        trajectories.extend(new_trajs)
        if render_mode and not accept_False_Done:
            if np.any(dones):
                for info in infos:
                    if isinstance(info['info'], Collision):
                        trajectories.pop(-1)

                    elif isinstance(info['info'], Timeout):
                        trajectories.pop(-1)
                        
                print(f'[current_traj]:{len(trajectories)}, [Done reason]:{infos[0]["info"]}')

            if epi_done_server is not None:
                epi_done_server(is_epi_done = np.any(dones), done_reason = str(infos[0]['info']))
                epi_done_server.pub_epi_info()
                
        if sample_until(trajectories):
            active &= ~dones

    if render_mode:
        if epi_done_server is not None:
            epi_done_server.close()

    rng.shuffle(trajectories)  # type: ignore[arg-type]
    for trajectory in trajectories:
        n_steps = len(trajectory.acts)
        # extra 1 for the end
        if isinstance(venv.observation_space, spaces.Dict):
            exp_obs = {}
            for k, v in venv.observation_space.items():
                assert v.shape is not None
                exp_obs[k] = (n_steps + 1,) + v.shape
        else:
            obs_space_shape = venv.observation_space.shape
            assert obs_space_shape is not None
            exp_obs = (n_steps + 1,) + obs_space_shape  # type: ignore[assignment]
        real_obs = trajectory.obs.shape
        assert real_obs == exp_obs, f"expected shape {exp_obs}, got {real_obs}"
        assert venv.action_space.shape is not None
        exp_act = (n_steps,) + venv.action_space.shape
        real_act = trajectory.acts.shape
        assert real_act == exp_act, f"expected shape {exp_act}, got {real_act}"
        exp_rew = (n_steps,)
        real_rew = trajectory.rews.shape
        assert real_rew == exp_rew, f"expected shape {exp_rew}, got {real_rew}"
    
    return trajectories



def make_demons(
    policy: AnyPolicy,
    venv: VecEnv,
    sample_until: GenTrajTerminationFn,
    rng: np.random.Generator,
    *,
    unwrap: bool = True,
    exclude_infos: bool = True,
    verbose: bool = True,
    from_human: bool = False, 
    accept_False_Done: bool = False,
    epi_done_server: Union[DemonServer, None] = None,
    **kwargs: Any,
) -> Sequence[types.TrajectoryWithRew]:

    trajs = generate_trajectories(
        policy,
        venv,
        sample_until,
        rng=rng,
        render_mode = True if from_human else False,
        accept_False_Done = accept_False_Done,
        epi_done_server = epi_done_server,
        **kwargs,
    )
    if unwrap:
        trajs = [unwrap_traj(traj) for traj in trajs]
    if exclude_infos:
        trajs = [dataclasses.replace(traj, infos=None) for traj in trajs]
    if verbose:
        stats = rollout_stats(trajs)
        logging.info(f"Rollout stats: {stats}")
    return trajs


def trajectories_to_dict(
    trajectories: Sequence[types.Trajectory],
) -> Dict[str, Sequence[Any]]:
    has_reward = [isinstance(traj, types.TrajectoryWithRew) for traj in trajectories]
    all_trajectories_have_reward = all(has_reward)
    if not all_trajectories_have_reward and any(has_reward):
        raise ValueError("Some trajectories have rewards but not all")

    trajectory_dict: Dict[str, Sequence[Any]] = dict(
        obs= [{key: obs for key, obs in traj.obs.items()} for traj in trajectories],
        acts=[traj.acts for traj in trajectories],
        infos=[
            traj.infos if traj.infos is not None else [{}] * len(traj)
            for traj in trajectories
        ],
        terminal=[traj.terminal for traj in trajectories],
    )

    trajectory_dict["infos"] = [
        [jsonpickle.encode(info) for info in traj_infos]
        for traj_infos in cast(Iterable[Iterable[Dict]], trajectory_dict["infos"])
    ]

    if all_trajectories_have_reward:
        trajectory_dict["rews"] = [
            cast(types.TrajectoryWithRew, traj).rews for traj in trajectories
        ]
    return trajectory_dict


def trajectories_to_dataset(
    trajectories: Sequence[types.Trajectory],
    info: Optional[datasets.DatasetInfo] = None,
) -> datasets.Dataset:
    """Convert a sequence of trajectories to a HuggingFace dataset."""
    if isinstance(trajectories, TrajectoryDatasetSequence):
        return trajectories.dataset
    else:
        return datasets.Dataset.from_dict(trajectories_to_dict(trajectories), info=info)


def save_demons(path: AnyPath, trajectories: Sequence[Trajectory]) -> None:
    p = util.parse_path(path)
    trajectories_to_dataset(trajectories).save_to_disk(p)
    logging.info(f"Dumped demonstrations to {p}.")

# def load_branch(
#     log_path: str , 
#     log_names: Union[List[str], str] , 
#     # rng: np.random.Generator
#     ) -> Sequence[Trajectory]:
    
#     init_trajectories = []
#     file_names = []
    
#     if isinstance(log_names , str):
#         log_names = [log_names]

#     for log_name in log_names:
#         for path in glob.glob(os.path.join(log_path, f"{glob.escape(log_name)}_[0-99]*")): 
#             file_name = path.split(os.sep)[-1]
#             ext = file_name.split("_")[-1]
#             path = os.path.join(log_path , log_name+'_'+str(int(ext)))
#             file_names.append(log_name+'_'+str(int(ext)))
#             init_trajectories.append(load_demons(path = path))
#     print(f'Find total demons folder {len(init_trajectories)} num.\n files: {file_names}.')
#     if len(init_trajectories) > 1:
#         init_trajectories = np.concatenate(init_trajectories)
#         # rng.shuffle(init_trajectories)
#         print(f'[Total demon folder]: {len(init_trajectories)}')

#     else:
#         init_trajectories = np.array(init_trajectories)
    
#     return init_trajectories.tolist()[0]


def load_branch(
    log_path: str, 
    log_names: Union[List[str], str], 
) -> Sequence[Trajectory]:
    
    init_trajectories = None
    file_names = []
    
    if isinstance(log_names, str):
        log_names = [log_names]

    for log_name in log_names:
        for path in glob.glob(os.path.join(log_path, f"{glob.escape(log_name)}_[0-99]*")): 
            file_name = path.split(os.sep)[-1]
            ext = file_name.split("_")[-1]
            path = os.path.join(log_path, log_name + '_' + str(int(ext)))
            file_names.append(log_name + '_' + str(int(ext)))
            
            current_trajectories = load_demons(path=path)
            
            if init_trajectories is None:
                init_trajectories = current_trajectories
            else:
                init_trajectories += current_trajectories
    
    print(f'Find total demons folder {len(file_names)} num.\nFiles: {file_names}.')
    print(f'[Total demon folder]: {len(init_trajectories)}')
    return init_trajectories


def load_demons(path: AnyPath) -> Sequence[Trajectory]:
    """Loads a sequence of trajectories saved by `save()` from `path`."""

    if os.path.isdir(path):  # huggingface datasets format
        dataset = datasets.load_from_disk(str(path))
        if not isinstance(dataset, datasets.Dataset):  # pragma: no cover
            raise ValueError(
                f"Expected to load a `datasets.Dataset` but got {type(dataset)}",
            )
        print('[Demon dataset]:',len(dataset))
        return CustomTrajectoryDatasetSequence(dataset)

    data = np.load(path, allow_pickle=True)  # works for both .npz and .pkl

    if isinstance(data, Sequence):  # pickle format
        warnings.warn("Loading old pickle version of Trajectories", DeprecationWarning)
        return data
    
    if isinstance(data, Mapping):  # .npz format
        warnings.warn("Loading old npz version of Trajectories", DeprecationWarning)
        num_trajs = len(data["indices"])
        fields = [
            # Account for the extra obs in each trajectory
            np.split(data["obs"], data["indices"] + np.arange(num_trajs) + 1),
            np.split(data["acts"], data["indices"]),
            np.split(data["infos"], data["indices"]),
            data["terminal"],
        ]
        if "rews" in data:
            fields = [
                *fields,
                np.split(data["rews"], data["indices"]),
            ]
            return [TrajectoryWithRew(*args) for args in zip(*fields)]
        else:
            return [Trajectory(*args) for args in zip(*fields)]  # pragma: no cover
    else:  # pragma: no cover
        raise ValueError(
            f"Expected either an .npz file or a pickled sequence of trajectories; "
            f"got a pickled object of type {type(data).__name__}",
        )


def flatten_trajectories(
    trajectories: Iterable[types.Trajectory],
) -> types.Transitions:
    keys = ["obs", "next_obs", "acts", "dones", "infos"]
    parts: Mapping[str, List[Any]] = {key: [] for key in keys}
    for traj in tqdm(trajectories):
        parts["acts"].append(traj.acts)

        obs = traj.obs
        parts["obs"].append(obs[:-1])
        parts["next_obs"].append(obs[1:])

        dones = np.zeros(len(traj.acts), dtype=bool)
        dones[-1] = traj.terminal
        parts["dones"].append(dones)

        if traj.infos is None:
            infos = np.array([{}] * len(traj))
        else:
            infos = traj.infos
        parts["infos"].append(infos)

    cat_parts = {
        key: types.concatenate_maybe_dictobs(part_list)
        for key, part_list in parts.items()
    }
    lengths = set(map(len, cat_parts.values()))
    assert len(lengths) == 1, f"expected one length, got {lengths}"
    return types.Transitions(**cat_parts)

