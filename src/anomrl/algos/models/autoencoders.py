# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------
from typing import Literal

import torch
import torch.nn.functional as F
from rldata.data_types import RLBatch

from anomrl.algos.models.base_module import BaseModule
from anomrl.algos.models.core_models import CnnAutoencoder


class RecAutoEncoder(BaseModule):
    def __init__(self, net_cfg: dict | None = None, **kwargs):
        super().__init__(**kwargs)
        self._init_net(net_cfg)

    def _init_net(self, net_cfg: dict | None = None):
        H, W, C = self.observation_shape
        self.ae = CnnAutoencoder(img_shape=(C, H, W), **(net_cfg or {}))

    def _forward(self, batch):
        obs = self._process_observations(batch)
        B, C, H, W = obs.shape
        obs = obs.view(B, C, H, W)
        out, z = self.ae(obs)
        z = z.view(B, -1)
        out = out.view(B, C, H, W)
        predictions = self._process_predictions(batch, out)
        return predictions, z

    def _compute_loss(self, pred, target):
        assert pred.shape == target.shape
        loss = F.mse_loss(pred, target, reduction="none")
        loss = loss.mean()
        return loss

    def _process_observations(self, batch: RLBatch):
        assert batch.observations.ndim == 5
        return batch.observations.flatten(0, 1)  # (B, T, C, H, W) -> (B*T, C, H, W)

    def _process_predictions(self, batch: RLBatch, prediction: torch.Tensor):
        return prediction.view(batch.observations.shape)  # (B*T, C, H, W)  -> (B, T, C, H, W)

    def _compute_target(self, batch: RLBatch) -> torch.Tensor:
        return batch.observations

    def _step(self, batch: RLBatch):
        pred, *_ = self._forward(batch)
        target = self._compute_target(batch)
        loss = self._compute_loss(pred, target)
        return pred, target, loss

    def training_step(self, batch: RLBatch) -> torch.Tensor:
        pred, target, loss = self._step(batch)
        return loss

    @torch.no_grad()
    def validation_step(self, batch: RLBatch) -> torch.Tensor:
        pred, target, loss = self._step(batch)
        return loss

    @torch.no_grad()
    def predict_step(self, batch: RLBatch) -> torch.Tensor:
        pred, z = self._forward(batch)
        return pred

    @torch.no_grad()
    def encode(self, batch: RLBatch) -> torch.Tensor:
        _, z = self._forward(batch)
        return z

    @torch.no_grad()
    def predict_img(self, batch: RLBatch) -> torch.Tensor:
        pred, _ = self._forward(batch)
        return pred


class PredAutoEncoder(RecAutoEncoder):
    def __init__(self, prediction_mode: Literal["absolute", "delta"] = "absolute", **kwargs):
        super().__init__(**kwargs)
        self.prediction_mode = prediction_mode

    def _process_predictions(self, batch: RLBatch, prediction: torch.Tensor):
        prediction = prediction.view(batch.observations.shape)  # (B*T, C, H, W)  -> (B, T, C, H, W)
        if self.prediction_mode == "absolute":
            return prediction
        else:
            return batch.next_observations + prediction

    def _compute_target(self, batch: RLBatch) -> torch.Tensor:
        if self.prediction_mode == "absolute":
            return batch.next_observations
        else:
            return batch.next_observations - batch.observations
