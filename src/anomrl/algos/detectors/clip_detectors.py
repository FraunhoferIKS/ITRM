# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------
# %%
from logging import getLogger
from typing import Literal

import clip
import numpy as np
import torch
import torch.nn.functional as F
from rldata.data_modules import RLDataModule
from rldata.data_types import RLBatch
from torchvision.transforms import Compose, Lambda, Normalize, Resize
from tqdm import tqdm

from anomrl.algos.detectors.base_detector import BaseDetector

logger = getLogger(__name__)


class ClipDetector(BaseDetector):
    def __init__(
        self, model_name="ViT-B/32", metric: Literal["cosine", "euclidean"] = "cosine", device="cuda", **kwargs
    ):
        super().__init__(device=device, **kwargs)
        self.model, _ = clip.load(model_name, device=self.device)
        self.model.eval()
        assert metric in ["cosine", "euclidean"], ValueError(f"Unknown metric: {metric}")
        self.metric = metric

    def _preprocess(self, image: torch.Tensor) -> torch.Tensor:
        x = image.flatten(0, 1)  # (B, T, H, W, C) -> (B*T, H, W, C)
        transform = Compose(
            [
                Resize(224),
                Lambda(lambda img: img / 255.0),
                Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
            ]
        )
        return transform(x)

    @torch.no_grad()
    def _get_embedding(self, image: torch.Tensor) -> torch.Tensor:
        features = self.model.encode_image(image)
        return features

    def _compute_score(self, z):
        if self.metric == "cosine":
            sim = F.cosine_similarity(z.unsqueeze(1), self.feature_bank.unsqueeze(0), dim=2)
            d = 1 - sim

        else:
            d = F.pairwise_distance(z.unsqueeze(1), self.feature_bank.unsqueeze(0), p=2)

        return d.min(dim=1).values.cpu().numpy()

    @torch.no_grad()
    def _predict_scores(self, batch: RLBatch) -> np.ndarray:
        assert batch.observations.ndim == 5, "Batch observations should be of shape (B, T, H, W, C)"
        B, T, *_ = batch.observations.shape
        x = self._preprocess(batch.observations)
        z = self._get_embedding(x)
        s = self._compute_score(z)
        scores = s.reshape(B, T)
        return scores

    def fit(self, data_module: RLDataModule, trainer_cfg: dict, callback_cfg: dict) -> None:
        feature_bank = []
        train_loader = data_module.get_dataloader("train", device=self.device)
        logger.info("Building feature bank for CLIP detector...")
        for batch in tqdm(train_loader):
            x = self._preprocess(batch.observations)
            z = self._get_embedding(x)
            feature_bank.append(z)
        self.feature_bank = torch.vstack(feature_bank)

    def __repr__(self):
        return f"ClipDetector(model_name={self.model.__class__.__name__})"
