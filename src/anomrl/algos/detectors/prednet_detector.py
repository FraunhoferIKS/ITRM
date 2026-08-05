import numpy as np
import torch
from rldata.data_types import RLBatch

from anomrl.algos.detectors.base_detector import TorchModelDetector
from anomrl.algos.models.prednet import PredNetModule


class PredNetDetector(TorchModelDetector):
    model_class = PredNetModule

    def _predict_scores(self, batch: RLBatch):
        pred = self.model.predict_step(batch)
        targets = batch.next_observations
        scores = self._score_fn(pred, targets)
        return scores

    def _score_fn(self, predictions: torch.Tensor, targets: torch.Tensor) -> np.ndarray:
        assert predictions.shape == targets.shape
        return torch.mean((predictions - targets) ** 2, dim=(2, 3, 4)).cpu().numpy()
