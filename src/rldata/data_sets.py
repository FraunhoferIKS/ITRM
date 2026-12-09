# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------
# %%
from abc import abstractmethod

import numpy as np
from torch.utils.data import Dataset

from rldata.data_buffer import RLDataBuffer
from rldata.data_types import RLItem


class RLDataSet(Dataset[RLItem]):
    def __init__(self, buffer: RLDataBuffer):
        self.buffer = buffer

    @abstractmethod
    def __len__(self) -> int: ...

    @abstractmethod
    def __getitem__(self, idx) -> RLItem: ...


class StepDataset(RLDataSet):
    def __len__(self):
        return self.buffer.n_steps

    def __getitem__(self, idx) -> RLItem:
        step_data = self.buffer.get_step(idx)
        return RLItem(
            observations=step_data.observations,
            actions=step_data.actions,
            next_observations=step_data.next_observations,
            labels=step_data.next_infos["is_anomaly"],
        )


class EpisodeDataset(RLDataSet):
    def __len__(self):
        return self.buffer.n_episodes

    def __getitem__(self, idx) -> RLItem:
        episode_data = self.buffer.get_episode(idx)
        return RLItem(
            observations=episode_data.observations,
            actions=episode_data.actions,
            next_observations=episode_data.next_observations,
            labels=episode_data.next_infos["is_anomaly"],
        )


class SubSequenceDataset(RLDataSet):
    def __init__(self, buffer: RLDataBuffer, seq_len: int, seed: int | None = None):
        super().__init__(buffer)
        self.seq_len = seq_len
        self.np_random = np.random.default_rng(seed)

    def __len__(self):
        return self.buffer.n_episodes

    def __getitem__(self, idx) -> RLItem:
        episode_data = self.buffer.get_episode(idx)
        L = len(episode_data.observations)
        if L <= self.seq_len:
            start_idx = 0
        else:
            start_idx = self.np_random.integers(0, L - self.seq_len)
        end_idx = start_idx + self.seq_len
        return RLItem(
            observations=episode_data.observations[start_idx:end_idx],
            actions=episode_data.actions[start_idx:end_idx],
            next_observations=episode_data.next_observations[start_idx:end_idx],
            labels=episode_data.next_infos["is_anomaly"][start_idx:end_idx],
        )
