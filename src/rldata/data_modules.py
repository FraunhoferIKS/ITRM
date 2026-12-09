# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------
# %%
from pathlib import Path
from typing import Callable, Literal

from torch.utils.data import DataLoader
from torchvision.transforms import Compose

from rldata.data_buffer import ImageDataBuffer, RLDataBuffer, VectorDataBuffer
from rldata.data_collate import Collate, InvAffine
from rldata.data_sets import EpisodeDataset, RLDataSet, StepDataset, SubSequenceDataset
from rldata.data_types import RLBatch


class RLDataModule:
    def __init__(
        self,
        env_id: str,
        data_id: str,
        data_dir: str | Path,
        batch_size: int,
        observation_type: Literal["Vector", "Image"] = "Vector",
        dataset_type: Literal["Step", "Episode", "SubSequence"] = "Step",
        normalize: bool = True,
        anomaly_splits: tuple[str, ...] = ("tiny", "medium", "strong", "extreme"),
        **dataset_kwargs,
    ):
        super().__init__()
        self.env_id = env_id
        self.data_id = data_id
        self._data_path = Path(data_dir) / data_id / env_id
        self._batch_size = batch_size
        self._observation_type = observation_type
        self._dataset_type = dataset_type
        self._dataset_kwargs = dataset_kwargs
        self._splits = self._find_all_splits()
        self.normal_splits = ["train", "val", "test"]
        assert all(s in self._splits for s in self.normal_splits), (
            f"Dataset at {self._data_path} must contain splits: {self.normal_splits}"
        )
        self.anomaly_splits = [s for s in self._splits.keys() if any(t in s for t in anomaly_splits)]

        self.normalize = normalize
        if self.normalize:
            self.act_mean, self.act_std = self.train_buffer.action_mean_std
            self.obs_mean, self.obs_std = self.train_buffer.observation_mean_std
            if self._observation_type == "Image":
                self.obs_mean = (self.obs_mean / 255.0).reshape(3, 1, 1)
                self.obs_std = (self.obs_std / 255.0).reshape(3, 1, 1)

    @property
    def train_buffer(self) -> RLDataBuffer:
        if not hasattr(self, "_train_buffer"):
            self._train_buffer = self.get_buffer("train")
        return self._train_buffer

    @property
    def observation_shape(self) -> tuple[int, ...]:
        return self.train_buffer.observation_shape

    @property
    def action_shape(self) -> tuple[int, ...]:
        return self.train_buffer.action_shape

    @property
    def _buffer_cls(self) -> type[RLDataBuffer]:
        return {"Vector": VectorDataBuffer, "Image": ImageDataBuffer}[self._observation_type]

    @property
    def _dataset_cls(self) -> type[RLDataSet]:
        return {"Step": StepDataset, "Episode": EpisodeDataset, "SubSequence": SubSequenceDataset}[self._dataset_type]

    def _find_all_splits(self) -> dict[str, Path]:
        splits = {}
        for p in self._data_path.iterdir():
            if p.name in splits:
                raise ValueError(f"Duplicate split found: {p.name}")
            if p.is_dir():
                splits[p.name] = p
        return splits

    def get_buffer(self, split_name: str) -> RLDataBuffer:
        if split_name not in self._splits:
            raise ValueError(f"Split {split_name} not found in {self._data_path}")
        elif split_name == "train" and hasattr(self, "_train_buffer"):
            return self._train_buffer
        else:
            return self._buffer_cls.load(self._splits[split_name])

    def get_dataset(self, split_name: str) -> RLDataSet:
        buffer = self.get_buffer(split_name)
        dataset = self._dataset_cls(buffer, **self._dataset_kwargs)
        return dataset

    def get_collate_fn(self, device="cpu") -> Callable:
        collate_fn = Collate(
            transforms=self._get_transforms(),
            device=device,
            to_tensor_images=self._observation_type == "Image",
            pad_sequence=self._dataset_type in ["Episode", "SubSequence"],
        )
        return collate_fn

    def get_dataloader(
        self, split_name: str, batch_size: int | None = None, device="cpu", **loader_kwargs
    ) -> DataLoader:
        dataset = self.get_dataset(split_name)
        collate_fn = self.get_collate_fn(device=device)

        dataloader: DataLoader[RLBatch] = DataLoader(
            dataset,
            batch_size=batch_size or self._batch_size,
            collate_fn=collate_fn,
            **loader_kwargs,
        )  # type: ignore

        return dataloader

    def _get_transforms(self) -> dict[str, Callable] | None:
        if self.normalize:
            return {
                "observations": InvAffine(self.obs_mean, self.obs_std),
                "next_observations": InvAffine(self.obs_mean, self.obs_std),
                "actions": InvAffine(self.act_mean, self.act_std),
            }
        else:
            self._transforms = None
