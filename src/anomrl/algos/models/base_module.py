# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------
from abc import abstractmethod

import torch
from rldata.data_types import RLBatch
from torch import nn


class BaseModule(nn.Module):
    def __init__(self, observation_shape: tuple[int, ...], action_shape: tuple[int, ...]):
        super().__init__()
        self.observation_shape = observation_shape
        self.action_shape = action_shape

    @abstractmethod
    def training_step(self, batch: RLBatch) -> torch.Tensor | dict[str, torch.Tensor]: ...

    @abstractmethod
    def validation_step(self, batch: RLBatch) -> torch.Tensor | dict[str, torch.Tensor]: ...

    @abstractmethod
    def predict_step(self, batch: RLBatch) -> torch.Tensor | dict[str, torch.Tensor]: ...
