# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------
from abc import abstractmethod

import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors

from anomrl.algos.detectors.base_detector import TorchModelDetector
from anomrl.algos.models import dist_utils
from anomrl.algos.models.itrm import Itrm, TOutput
from rldata.data_types import RLBatch


class RssmDetector(TorchModelDetector):
    model_class = Itrm
    model: Itrm

    def __init__(self, rollout_type="stochastic", **kwargs) -> None:
        super().__init__(**kwargs)
        self.rollout_type = rollout_type

    def _predict_scores(self, batch: RLBatch):
        pred = self.model.predict_step(batch, rollout_type=self.rollout_type)
        scores = self._score_fn(batch, pred)
        return scores

    @abstractmethod
    def _score_fn(self, batch: RLBatch, predictions: TOutput) -> np.ndarray: ...


class ItrmDetectorRecon(RssmDetector):
    def _score_fn(self, batch: RLBatch, predictions: TOutput) -> np.ndarray:
        recon_obs = predictions["recon_obs"]
        targets = batch.next_observations
        assert recon_obs.shape == targets.shape
        scores = torch.mean((recon_obs - targets) ** 2, dim=(2, 3, 4)).cpu().numpy()
        return scores


class RssmKLD(RssmDetector):
    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)

    def _score_fn(self, batch: RLBatch, predictions: TOutput) -> np.ndarray:
        kl_divergence = dist_utils.safe_kl_divergence(predictions["posterior_dist"], predictions["prior_dist"])
        return kl_divergence.cpu().numpy()


class RssmPPM(ItrmDetectorRecon):
    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)

    @torch.no_grad()
    def _score_fn(self, batch: RLBatch, predictions: TOutput) -> np.ndarray:
        B, T, C, H, W = batch.observations.shape
        x_hat_prior = self.model.decoder(
            torch.cat([predictions["priors"], predictions["hidden_states"]], dim=-1).flatten(0, 1)
        ).view(B, T, C, H, W)
        x_hat_post = self.model.decoder(
            torch.cat([predictions["posteriors"], predictions["hidden_states"]], dim=-1).flatten(0, 1)
        ).view(B, T, C, H, W)

        score = (x_hat_prior - x_hat_post).abs().mean(dim=(2, 3, 4)).cpu().numpy()
        return score
