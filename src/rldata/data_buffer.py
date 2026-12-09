# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------
# %%
import json
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, SupportsFloat, TypeVar

import gymnasium as gymnasium
import numpy as np
import torch
from numpy.typing import DTypeLike

from rldata import video
from rldata.data_types import RLData

logger = logging.getLogger(__name__)

InfoDictType = dict[str, str | SupportsFloat | bool]

TDataBuffer = TypeVar("TDataBuffer", bound="RLDataBuffer")


class RLDataBuffer(ABC):
    """
    Reinforcement Learning Data Buffer for storing and managing experience tuples.

    data is stored in a trailing manner:
    e.g. an episode with 3 steps, has 4 oservations/infos and 3 actions/rewards/terminals(--> one trailing 0):
                        t=0     t=1     t=2     t=3     t=4
        observations:   X       X       X       X       X   ...
        actions:        X       X       X       -       X   ...
        rewards:        X       X       X       -       X   ...
        terminals:      X       X       done    -       X   ...
        infos:          X       X       X       X       X   ...
        episode_ids:    0       0       0       -       1   ...

    This trailing storage allows for persistent access to next observations and infos.
    """

    def __init__(
        self,
        observation_shape: tuple[int, ...],
        action_shape: tuple[int, ...],
        max_size: int,
        observation_dtype: DTypeLike | str = np.float32,
        action_dtype: DTypeLike | str = np.float32,
        store_info_keys: InfoDictType | None = None,
    ):
        """
        Args:
            observation_shape: Shape of the observation space
            action_shape: Shape of the action space
            max_size: Maximum number of steps to store in the buffer
            observation_dtype: Data type for observations
            action_dtype: Data type for actions
            store_info_keys: Optional dictionary specifying which info keys to store and their default values
        """

        self.logger = logging.getLogger(self.__class__.__name__)

        if observation_shape == ():
            observation_shape = (1,)
            self.logger.debug("Observation shape is empty, setting to (1,)")
        if action_shape == ():
            action_shape = (1,)
            self.logger.debug("Action shape is empty, setting to (1,)")
        self._observations = np.zeros((max_size, *observation_shape), dtype=observation_dtype)
        self._actions = np.empty((max_size, *action_shape), dtype=action_dtype)
        self._rewards = np.empty((max_size,), dtype=np.float32)
        self._terminals = np.zeros((max_size,), dtype=bool)
        self._starts = np.zeros((max_size,), dtype=bool)
        self._infos = {}
        self.store_info_keys = store_info_keys or {}

        for k, v in self.store_info_keys.items():
            assert isinstance(v, (str, SupportsFloat, bool)), (
                f"Default values in store_info_keys must be of type str, float, or bool. Got: {k}: {type(v)}"
            )
        for key, default_value in self.store_info_keys.items():
            self._infos[key] = np.zeros((max_size,), dtype=np.asarray(default_value).dtype)

        self.max_size = max_size
        self.ptr = -1

        self.logger.debug(
            f"Initialized RLDataBuffer with max size {max_size} | "
            f"obs: {self._observations.shape}, {self._observations.dtype} | "
            f"action: {self._actions.shape}, {action_dtype}"
        )
        self._print_memory_usage()

    def _print_memory_usage(self):
        def _get_mem(arr: np.ndarray) -> float:
            return arr.nbytes / (1024**3)

        import psutil

        process = psutil.Process()

        expected_mem_usage = (
            f"Expected memory usage: \n"
            f"  observations: {_get_mem(self._observations):.2f} GB \n"
            f"  actions: {_get_mem(self._actions):.2f} GB, \n"
            f"  rewards: {_get_mem(self._rewards):.2f} GB \n"
            f"  terminals: {_get_mem(self._terminals):.2f} GB \n"
        )
        for key, value in self._infos.items():
            expected_mem_usage += f"  info - {key}: {_get_mem(value):.2f} GB \n"

        self.logger.debug(expected_mem_usage)
        self.logger.debug(f"Current Memory used: {process.memory_info().rss / (1024**3):.2f} GB")

    @property
    def _valid_indices(self) -> np.ndarray:
        """indices of steps (where previous is not terminal)"""
        non_term = np.flatnonzero(~self._terminals[: self.ptr - 1])
        return np.concatenate(([0], non_term + 1))

    @property
    def _episode_starts(self) -> np.ndarray:
        """Indices of the first step in each episode."""
        return np.where(self._starts[: self.ptr])[0]

    @property
    def _episode_ends(self) -> np.ndarray:
        """Indices of the last step in each episode."""
        ends = np.where(self._terminals[: self.ptr])[0]
        if ends[-1] != self.ptr - 1:  # include incomplete last episode
            ends = np.concatenate((ends, [self.ptr - 1]))
        return ends

    @property
    def _episode_ids(self) -> np.ndarray:
        return np.cumsum(self._starts[: self.ptr + 1]) - 1

    @property
    def n_steps(self) -> int:
        return len(self._valid_indices)

    @property
    def n_episodes(self) -> int:
        return len(self._episode_starts)

    @property
    def observation_shape(self) -> tuple[int, ...]:
        return self._observations.shape[1:]

    @property
    def action_shape(self) -> tuple[int, ...]:
        return self._actions.shape[1:]

    def _add_info(self, info: InfoDictType):
        for key, default_value in self.store_info_keys.items():
            self._infos[key][self.ptr] = info.get(key, default_value)

    def add_initial_step(self, observation: np.ndarray | np.number, info: dict[str, Any]):
        assert self.ptr < self.max_size, "Replay buffer overflow"
        self.ptr += 1
        self._observations[self.ptr] = observation
        self._add_info(info)
        self._starts[self.ptr] = True

    def add_step(
        self,
        observation: np.ndarray | np.number,
        action: np.ndarray | np.number,
        reward: float,
        terminal: bool,
        info: InfoDictType,
    ):
        assert self.ptr < self.max_size, "Replay buffer overflow"
        if self._terminals[self.ptr - 1] or self.ptr == -1:
            raise ValueError("An initial step is required before adding a regular step.")
        action = np.atleast_1d(action)
        observation = np.atleast_1d(observation)
        assert observation.dtype == self._observations.dtype, (
            f"Observation dtype mismatch. got: {observation.dtype}, expected: {self._observations.dtype}"
        )
        assert observation.shape == self._observations.shape[1:], (
            f"Observation shape mismatch. got: {observation.shape}, expected: {self._observations.shape[1:]}"
        )
        assert action.dtype == self._actions.dtype, (
            f"Action dtype mismatch. got {action.dtype}, expected: {self._actions.dtype}"
        )
        assert action.shape == self._actions.shape[1:], (
            f"Action shape mismatch. got: {action.shape}, expected: {self._actions.shape[1:]}"
        )
        self._actions[self.ptr] = np.asarray(action, dtype=self._actions.dtype)
        self._rewards[self.ptr] = np.asarray(reward, dtype=self._rewards.dtype)
        self._terminals[self.ptr] = np.asarray(terminal, dtype=self._terminals.dtype)
        self.ptr += 1
        # offset by one
        self._observations[self.ptr] = np.asarray(observation, dtype=self._observations.dtype)
        self._add_info(info)

    def add_trajectory(self, observations, actions, rewards, terminals, infos):
        num_steps = len(rewards)
        assert len(observations) == num_steps + 1, "Observations length mismatch."
        assert len(infos) == num_steps + 1, "Infos length mismatch."
        assert len(actions) == num_steps, "Actions length mismatch."
        assert len(terminals) == num_steps, "Terminals length mismatch."
        for t in range(num_steps):
            if t == 0:
                self.add_initial_step(observations[t], infos[t])
            self.add_step(observations[t + 1], actions[t], rewards[t], terminals[t], infos[t + 1])

    def get_step(self, step_id: int) -> RLData:
        valid_idx = self._valid_indices[int(step_id)]
        return self._get_step_data(valid_idx, valid_idx + 1)

    def get_episode(self, episode_id: int) -> RLData:
        start, end = self._get_episode_ids(int(episode_id))
        return self._get_step_data(start, end)

    def _get_step_data(self, start_idx: int, end_idx: int) -> RLData:
        """idx can be an int, slice
        Note: The returned data does only share memory with the buffer if idx is a slice or int
            Otherwise, a copy is made.
        see: https://numpy.org/doc/stable/user/basics.indexing.html#advanced-indexing
        """

        return RLData(
            observations=self._observations[start_idx:end_idx],
            actions=self._actions[start_idx:end_idx],
            infos={key: self._infos[key][start_idx:end_idx] for key in self._infos},
            rewards=self._rewards[start_idx:end_idx],
            dones=self._terminals[start_idx:end_idx],
            next_observations=self._observations[start_idx + 1 : end_idx + 1],
            next_infos={key: self._infos[key][start_idx + 1 : end_idx + 1] for key in self._infos},
            episode_ids=self._episode_ids[start_idx:end_idx],
        )

    def _get_episode_ids(self, episode_id: int) -> tuple[int, int]:
        assert isinstance(episode_id, int)
        assert 0 <= episode_id < self.n_episodes, "Invalid episode ID."
        start_idx = self._episode_starts[episode_id]
        end_idx = self._episode_ends[episode_id] + 1  # include terminal step
        return start_idx, end_idx

    def _compute_mean_std(self, arr) -> tuple[np.ndarray, np.ndarray]:
        axis = tuple(range(0, arr.ndim - 1))
        std, mean = torch.std_mean(torch.as_tensor(arr, dtype=torch.float32), dim=axis)
        return mean.numpy(), std.numpy()

    def _compute_observation_mean_std(self) -> tuple[np.ndarray, np.ndarray]:
        return self._compute_mean_std(self._observations[: self.ptr + 1])

    def _compute_action_mean_std(self) -> tuple[np.ndarray, np.ndarray]:
        return self._compute_mean_std(self._actions[self._valid_indices])

    @property
    def action_mean_std(self) -> tuple[np.ndarray, np.ndarray]:
        if not hasattr(self, "_action_mean_std"):
            self._action_mean_std = self._compute_action_mean_std()
        return self._action_mean_std

    @property
    def observation_mean_std(self) -> tuple[np.ndarray, np.ndarray]:
        if not hasattr(self, "_observation_mean_std"):
            self._observation_mean_std = self._compute_observation_mean_std()
        return self._observation_mean_std

    @property
    def metadata(self) -> dict:
        if not hasattr(self, "_metadata"):
            self._metadata = {"stats": self._compute_stats()}
        return self._metadata

    def _compute_stats(self) -> dict[str, float]:
        cum_rewards = []
        ep_lengths = []
        for i in range(self.n_episodes):
            episode_data = self.get_episode(i)
            cum_rewards.append(episode_data.rewards.sum())
            ep_lengths.append(len(episode_data.rewards))
        return {
            "cum_reward_mean": np.mean(cum_rewards).item(),
            "cum_reward_std": np.std(cum_rewards).item(),
            "ep_length_mean": np.mean(ep_lengths).item(),
            "ep_length_std": np.std(ep_lengths).item(),
            "n_episodes": self.n_episodes,
            "n_steps": self.n_steps,
        }

    def _copy_data(self, data: dict[str, np.ndarray]):
        assert len(set(arr.shape[0] for arr in data.values())) == 1, "All data arrays must have the same length."
        for k, arr in data.items():
            assert len(getattr(self, f"_{k}")) >= len(arr)
            getattr(self, f"_{k}")[: len(arr)] = arr

    def save(self, data_dir: str | Path):
        data_dir = Path(data_dir)
        data_dir.mkdir(parents=True, exist_ok=True)
        self._save_data(data_dir)
        self._save_infos(data_dir)
        self._save_observations(data_dir)
        self._save_meatadata(data_dir)

    def _save_data(self, data_dir: Path):
        idx = self.ptr + 1
        data = {
            "actions": self._actions[:idx],
            "rewards": self._rewards[:idx],
            "terminals": self._terminals[:idx],
            "starts": self._starts[:idx],
        }
        np.savez_compressed(data_dir / "data.npz", **data)

    def _save_infos(self, data_dir: Path):
        idx = self.ptr + 1
        info_data = {key: value[:idx] for key, value in self._infos.items()}
        np.savez_compressed(data_dir / "infos.npz", **info_data)

    @abstractmethod
    def _save_observations(self, data_dir: Path): ...

    def _save_meatadata(self, data_dir: Path):
        with open(data_dir / "metadata.json", "w") as f:
            json.dump(self.metadata, f, indent=4)

    @classmethod
    def load(cls: type[TDataBuffer], data_dir: str | Path) -> TDataBuffer:
        data_dir = Path(data_dir)
        assert data_dir.exists(), f"Data directory {data_dir} does not exist."
        data = cls._load_data(data_dir)
        infos = cls._load_infos(data_dir)
        observations = cls._load_observations(data_dir)
        metadata = cls._load_metadata(data_dir)

        buffer = cls(
            observation_shape=observations.shape[1:],
            action_shape=data["actions"].shape[1:],
            max_size=data["actions"].shape[0],
            observation_dtype=observations.dtype,
            action_dtype=data["actions"].dtype,
        )

        buffer._copy_data(data)
        buffer._copy_data({"observations": observations})
        buffer._infos = infos
        buffer._metadata = metadata
        buffer.ptr = data["actions"].shape[0] - 1
        return buffer

    @classmethod
    def _load_data(cls, data_dir: Path):
        data = np.load(data_dir / "data.npz", allow_pickle=True)
        return data

    @classmethod
    def _load_infos(cls, data_dir: Path):
        info_data = np.load(data_dir / "infos.npz", allow_pickle=True)
        infos = {k: v for k, v in info_data.items()}
        return infos

    @classmethod
    @abstractmethod
    def _load_observations(cls, data_dir: Path) -> np.ndarray: ...

    @classmethod
    def _load_metadata(cls, data_dir: Path) -> dict:
        with open(data_dir / "metadata.json", "r") as f:
            metadata = json.load(f)
        return metadata


class VectorDataBuffer(RLDataBuffer):
    def _save_observations(self, data_dir: Path):
        idx = self.ptr + 1
        np.savez_compressed(data_dir / "vector_observations.npz", observations=self._observations[:idx])

    @classmethod
    def _load_observations(cls, data_dir: Path) -> np.ndarray:
        data = np.load(data_dir / "vector_observations.npz", allow_pickle=True)
        return data["observations"]


class ImageDataBuffer(RLDataBuffer):
    def _save_observations(self, data_dir: Path, lossless: bool = False):
        self.logger.debug("Saving observations as videos...")
        if lossless:
            video.save_video_iio(
                frames=self._observations[: self.ptr + 1],
                save_path=str(data_dir / "image_observations.mp4"),
                codec="png",
            )
        else:
            video.save_video_cv2(
                frames=self._observations[: self.ptr + 1], save_path=str(data_dir / "image_observations.mp4")
            )

    @classmethod
    def _load_observations(cls, data_dir: Path) -> np.ndarray:
        frames = video.load_video_cv2(str(data_dir / "image_observations.mp4"))
        return frames


def build_buffer(
    env: gymnasium.Env, max_size: int = int(1e6), store_info_keys=None
) -> VectorDataBuffer | ImageDataBuffer:
    assert isinstance(env.observation_space, gymnasium.spaces.Box), "observation space must be Box."
    assert isinstance(env.action_space, gymnasium.spaces.Box), "action space must be Box."

    if len(env.observation_space.shape) == 1:
        buffer_cls = VectorDataBuffer
    elif len(env.observation_space.shape) == 3:
        buffer_cls = ImageDataBuffer
    else:
        raise ValueError("Unsupported observation space shape for buffer creation.")

    if store_info_keys is None:
        store_info_keys = env.reset()[1]

    buffer = buffer_cls(
        observation_shape=env.observation_space.shape,
        action_shape=env.action_space.shape,
        observation_dtype=env.observation_space.dtype,
        action_dtype=env.action_space.dtype,
        max_size=max_size,
        store_info_keys=store_info_keys,
    )
    return buffer
