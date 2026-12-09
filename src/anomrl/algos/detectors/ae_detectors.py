# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------
import numpy as np
import torch
from rldata.data_types import RLBatch

from anomrl.algos.detectors.base_detector import TorchModelDetector
from anomrl.algos.models.autoencoders import PredAutoEncoder, RecAutoEncoder


class RecAeDetector(TorchModelDetector):
    model_class = RecAutoEncoder

    def _predict_scores(self, batch: RLBatch):
        pred = self.model.predict_step(batch)
        targets = batch.observations
        scores = self._score_fn(pred, targets)
        return scores

    def _score_fn(self, predictions: torch.Tensor, targets: torch.Tensor) -> np.ndarray:
        assert predictions.shape == targets.shape
        return torch.mean((predictions - targets) ** 2, dim=(2, 3, 4)).cpu().numpy()


class PredAEDetector(RecAeDetector):
    model_class = PredAutoEncoder

    def _predict_scores(self, batch: RLBatch):
        pred = self.model.predict_step(batch)
        targets = batch.next_observations
        scores = self._score_fn(pred, targets)
        return scores
