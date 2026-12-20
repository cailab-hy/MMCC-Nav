import dataclasses
import os
import warnings
from typing import (
    Optional,
    TypeVar,
    Union,
    Dict,
    Sequence,
    cast
)

import numpy as np
import torch as th

T = TypeVar("T")

AnyPath = Union[str, bytes, os.PathLike]
AnyTensor = Union[np.ndarray, th.Tensor]
TensorVar = TypeVar("TensorVar", np.ndarray, th.Tensor)
from imitation.data.types import  Trajectory, _rews_validation
from imitation.data.huggingface_utils import TrajectoryDatasetSequence, _LazyDecodedList

import datasets
import numpy as np

from imitation.data import types

@dataclasses.dataclass(frozen=True)
class CustomTrajectory(Trajectory):

    def __post_init__(self):
        """Performs input validation: check shapes are as specified in docstring."""
        if not isinstance(self.obs, Dict):
            if len(self.obs) != len(self.acts) + 1:
                raise ValueError(
                    "expected one more observations than actions: "
                    f"{len(self.obs)} != {len(self.acts)} + 1",
                )
        if self.infos is not None and len(self.infos) != len(self.acts):
            raise ValueError(
                "infos when present must be present for each action: "
                f"{len(self.infos)} != {len(self.acts)}",
            )
        if len(self.acts) == 0:
            raise ValueError("Degenerate trajectory: must have at least one action.")


@dataclasses.dataclass(frozen=True, eq=False)
class CustomTrajectoryWithRew(CustomTrajectory):
    """A `Trajectory` that additionally includes reward information."""

    rews: np.ndarray
    """Reward, shape (trajectory_len, ). dtype float."""

    infos: Optional[np.ndarray]
    """An array of info dicts, shape (trajectory_len, ).

    The info dict is returned by some environments `step()` and contains auxiliary
    diagnostic information. For example the monitor wrapper adds an info dict
    to the last step of each episode containing the episode return and length.
    """
    def __post_init__(self):
        """Performs input validation, including for rews."""
        super().__post_init__()
        _rews_validation(self.rews, self.acts)


class CustomTrajectoryDatasetSequence(TrajectoryDatasetSequence):
    """A wrapper to present an HF dataset as a sequence of trajectories.

    Converts the dataset to a sequence of trajectories on the fly.
    """

    def __init__(self, dataset: datasets.Dataset):
        """Construct a TrajectoryDatasetSequence."""

        def numpy_transform(batch):
            # No need to convert infos to a numpy array.
            # This speeds up the conversion quite a lot
            return {
                key: np.asarray(val) if key != "infos" else val
                for key, val in batch.items()
            }
        self._dataset = dataset.with_transform(numpy_transform)
        self._trajectory_class = (
            CustomTrajectoryWithRew if "rews" in dataset.features else CustomTrajectory
        )

    def __add__(self, other):
        if not isinstance(other, CustomTrajectoryDatasetSequence):
            return NotImplemented

        # Concatenate the datasets
        new_dataset = datasets.concatenate_datasets([self._dataset, other._dataset])

        # Return a new instance of CustomTrajectoryDatasetSequence with the concatenated dataset
        return CustomTrajectoryDatasetSequence(new_dataset)

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            return [self[i] for i in range(*idx.indices(len(self)))]
        else:
            # Extract the trajectory kwargs from the dataset
            kwargs = self._dataset[idx]

            # Ensure that the infos are decoded lazily using jsonpickle
            kwargs["infos"] = _LazyDecodedList(kwargs["infos"])
            ## transform observations
            if isinstance(kwargs['obs'], Dict):
                for key, item in kwargs['obs'].items():
                    kwargs['obs'][key] = np.array(item)
                kwargs['obs'] = types.maybe_wrap_in_dictobs(kwargs['obs'])
            return self._trajectory_class(**kwargs)

    def __iter__(self):
        """Return an iterator over the trajectories in the dataset."""
        for idx in range(len(self)):
            yield self[idx]