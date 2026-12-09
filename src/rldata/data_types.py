# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------
from dataclasses import dataclass, fields

import numpy as np
import torch
from numpy.typing import NDArray


@dataclass
class DataContainer:
    def __len__(self) -> int:
        # return the length of the first arraylike attribute
        first_array = next(iter(self._arrays.values()))
        return len(first_array)

    def __post_init__(self):
        self._dicts = {}
        self._arrays = {}
        for field in fields(self):
            val = getattr(self, field.name)
            if isinstance(val, dict):
                self._dicts[field.name] = val
            elif isinstance(val, (np.ndarray, torch.Tensor)):
                self._arrays[field.name] = val
            else:
                raise TypeError(f"Unsupported attribute type: {type(val)} for attribute '{field.name}'")

        # check if all arraylike items have the same first dimension (T)
        for key, val in self._arrays.items():
            assert len(val) == len(self), (
                f"All array-like attributes must have the same first dimension. Mismatch found at attribute '{key}'."
            )

    def __repr__(self) -> str:
        array_info = ", ".join(f"{k}:{v.shape}" for k, v in self._arrays.items())
        dict_info = ", ".join(f"{k}:[{', '.join(v.keys())}]" for k, v in self._dicts.items())
        return f"{self.__class__.__name__}({array_info} {dict_info})"


@dataclass(repr=False)
class RLData(DataContainer):
    observations: NDArray[np.float32 | np.uint8]
    actions: NDArray[np.float32]
    infos: dict[str, NDArray]
    rewards: NDArray[np.float32]
    dones: NDArray[np.bool_]
    next_observations: NDArray[np.float32 | np.uint8]
    next_infos: dict[str, NDArray]
    episode_ids: NDArray[np.int64]


@dataclass(repr=False)
class RLItem(DataContainer):
    observations: NDArray[np.float32 | np.uint8]
    actions: NDArray[np.float32]
    next_observations: NDArray[np.float32 | np.uint8]
    labels: NDArray[np.float32]


@dataclass(repr=False)
class RLBatch(DataContainer):
    observations: torch.Tensor
    actions: torch.Tensor
    next_observations: torch.Tensor
    labels: torch.Tensor
    mask: torch.BoolTensor
