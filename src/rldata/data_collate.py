# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------
from typing import Callable

import numpy as np
import torch
import torch.nn as nn

from rldata.data_types import RLBatch, RLItem


def stack_sequences(batches: list[RLItem], device: str) -> dict[str, torch.Tensor]:
    t_dict = {}
    for k in ["observations", "actions", "next_observations", "labels"]:
        arr = np.stack([getattr(b, k) for b in batches], axis=0)
        t_dict[k] = torch.as_tensor(arr, device=device)
    t_dict["mask"] = torch.ones_like(t_dict["labels"]).bool()
    assert len(set(x.shape[:2] for x in t_dict.values())) == 1, (
        "All tensors must have the same first two dimensions after stacking."
    )
    return t_dict


def pad_sequences(batches: list[RLItem], device: str) -> dict[str, torch.Tensor]:
    t_dict = {}

    for k in ["observations", "actions", "next_observations", "labels"]:
        t = [torch.as_tensor(getattr(x, k), device=device) for x in batches]
        t_dict[k] = torch.nn.utils.rnn.pad_sequence(t, batch_first=True)
    t_dict["mask"] = torch.nn.utils.rnn.pad_sequence(
        [torch.ones(len(getattr(x, "observations"))) for x in batches], batch_first=True
    ).bool()
    assert len(set(x.shape[:2] for x in t_dict.values())) == 1, (
        "All tensors must have the same first two dimensions after padding."
    )
    return t_dict


class InvAffine(nn.Module):
    """A custom normalization layer.
    Note:
        Currently we compute mean/std directly using the buffer without any scaling (e.g. no dividing by 255)
        That means for images, we compute channel wise mean/std in unit8 range [0, 255] and not in float32 [0, 1] range.
        However, after this normalization, no further scaling is necessary so we can omit /255.
    """

    def __init__(self, loc, scale):
        super().__init__()
        self.loc = torch.as_tensor(loc, dtype=torch.float32)
        self.scale = torch.as_tensor(scale, dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.device != self.loc.device:
            self.loc = self.loc.to(x.device)
            self.scale = self.scale.to(x.device)
        t = (x - self.loc) / (self.scale + 1e-8)
        return t


class ToTensorImages(nn.Module):
    """Convert images from uint8 to float32 and scale to [0, 1] range."""

    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 1, 4, 2, 3).contiguous()
        x = x.float() / 255.0
        return x


class Collate(nn.Module):
    def __init__(
        self,
        transforms: dict[str, Callable] | None = None,
        device: str = "cpu",
        to_tensor_images=False,
        pad_sequence=False,
        permute_images=True,
    ):
        super().__init__()
        self.transforms = transforms
        self.device = device
        self.to_tensor_images = to_tensor_images
        self.pad_sequence = pad_sequence
        self.permute_images = permute_images

    def __call__(self, data_items: list[RLItem]) -> RLBatch:
        if self.pad_sequence:
            t_dict = pad_sequences(data_items, device=self.device)
        else:
            t_dict = stack_sequences(data_items, device=self.device)

        if self.to_tensor_images:
            t_dict["observations"] = ToTensorImages()(t_dict["observations"])
            t_dict["next_observations"] = ToTensorImages()(t_dict["next_observations"])

        if self.transforms is not None:
            for key, transform in self.transforms.items():
                t_dict[key] = transform(t_dict[key])

        return RLBatch(**t_dict)
