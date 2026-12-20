import os
from typing import Callable

from stable_baselines3.common.callbacks import BaseCallback

from crowd_nav.experiments.model_registry import write_checkpoint_metadata


class MetadataCheckpointCallback(BaseCallback):
    def __init__(
        self,
        *,
        save_freq,
        save_path,
        name_prefix,
        metadata_builder,
        verbose=0
    ):
        super(MetadataCheckpointCallback, self).__init__(verbose=verbose)
        self.save_freq = int(save_freq)
        self.save_path = save_path
        self.name_prefix = name_prefix
        self.metadata_builder = metadata_builder  # type: Callable[[int], dict]

    def _on_step(self):
        if self.save_freq <= 0:
            raise ValueError("save_freq must be positive")

        if self.n_calls % self.save_freq == 0:
            os.makedirs(self.save_path, exist_ok=True)
            path_without_ext = os.path.join(
                self.save_path,
                "{prefix}_{timesteps}_steps".format(
                    prefix=self.name_prefix,
                    timesteps=self.num_timesteps,
                ),
            )
            self.model.save(path_without_ext)
            metadata = self.metadata_builder(self.num_timesteps)
            write_checkpoint_metadata(path_without_ext + ".zip", metadata)
            if self.verbose > 0:
                print(
                    "Saved checkpoint and metadata: {path}.zip".format(
                        path=path_without_ext
                    )
                )

        return True
