# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------
import logging
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import torch

import anomrl.algos.trainers.callbacks as callbacks
from anomrl.algos.models.base_module import BaseModule
from anomrl.algos.trainers.torch_trainer import TorchTrainer
from rldata.data_modules import RLDataModule
from rldata.data_types import RLBatch

logger = logging.getLogger(__name__)


class BaseDetector(ABC):
    def __init__(self, observation_shape: tuple[int, ...], action_shape: tuple[int, ...], device: str | None = None):
        self.observation_shape = observation_shape
        self.action_shape = action_shape
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    @abstractmethod
    def fit(self, data_module: RLDataModule, trainer_cfg: dict, callback_cfg: dict) -> None: ...

    @abstractmethod
    def _predict_scores(self, batch: RLBatch) -> np.ndarray: ...

    def predict_scores(self, batch: RLBatch) -> np.ndarray:
        scores = self._predict_scores(batch)
        assert scores.shape == batch.labels.shape
        return scores

    def post_train(self, data_module: RLDataModule) -> None:
        pass

    def save_model(self, path: str | Path) -> None:
        pass

    def load_model(self, path: str | Path) -> None:
        pass


class TorchModelDetector(BaseDetector):
    model_class: type[BaseModule]

    def __init__(
        self,
        observation_shape: tuple[int, ...],
        action_shape: tuple[int, ...],
        model_cfg: dict | None = None,
        device: str | None = None,
    ):
        super().__init__(observation_shape=observation_shape, action_shape=action_shape, device=device)
        self.model = self.model_class(
            observation_shape=observation_shape, action_shape=action_shape, **(model_cfg or {})
        )
        self.model.to(self.device)

    def fit(self, data_module: RLDataModule, trainer_cfg: dict, callback_cfg: dict) -> None:
        cb_list = []
        for cb_name, cb_params in callback_cfg.items():
            cb_class = getattr(callbacks, cb_name)
            cb_list.append(cb_class(**cb_params, _locals=locals()))

        trainer = TorchTrainer(**trainer_cfg, callbacks=cb_list)
        trainer.fit(
            model=self.model,
            train_loader=data_module.get_dataloader("train", device=self.device, shuffle=True),
            val_loader=data_module.get_dataloader("val", device=self.device),
        )

    def save_model(self, path: str | Path) -> None:
        torch.save(self.model.state_dict(), path)

    def predict_scores(self, batch: RLBatch) -> np.ndarray:
        self.model.to(self.device)
        self.model.eval()
        return super().predict_scores(batch)

    def load_model(self, path: str | Path) -> None:
        self.model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))

    def __repr__(self) -> str:
        class_name = self.__class__.__name__
        model_repr = self.model.__repr__().replace("\n", "\n  ")
        return f"{class_name}(\n (model): {model_repr} \n)"
