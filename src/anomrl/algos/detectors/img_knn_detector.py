# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------
import numpy as np
import torch
from rldata.data_modules import RLDataModule
from rldata.data_types import RLBatch
from sklearn.neighbors import NearestNeighbors
from torchvision import transforms
from torchvision.models.resnet import ResNet, resnet18
from tqdm import tqdm

from anomrl.algos.detectors.base_detector import BaseDetector


class KnnResNetDetector(BaseDetector):
    model_class = ResNet

    def __init__(self, n_neighbors=1, device="cuda", **kwargs):
        super().__init__(device=device, **kwargs)
        self.k = n_neighbors
        self.knn = NearestNeighbors(n_neighbors=n_neighbors)
        self.model = resnet18(weights="IMAGENET1K_V1")
        self.model.eval()
        self.model.to(self.device)
        self.activations: torch.Tensor

        def hook_fn(module, input, output):
            self.activations = output

        self.model.avgpool.register_forward_hook(hook_fn)

    def _preprocess(self, image: torch.Tensor) -> torch.Tensor:
        x = image.flatten(0, 1)  # (B, T, H, W, C) -> (B*T, H, W, C)
        transform = transforms.Compose(
            [
                transforms.Resize(224),
                transforms.Lambda(lambda img: img / 255.0),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        return transform(x)

    def _predict_scores(self, batch: RLBatch):
        B, T, *_ = batch.observations.shape
        z = self._extract_features(batch).cpu().numpy()
        dists, _ = self.knn.kneighbors(z, return_distance=True)
        dists = dists.reshape(B, T, self.k)
        scores = dists.mean(-1)
        return scores

    @torch.no_grad()
    def _extract_features(self, batch: RLBatch) -> torch.Tensor:
        x = self._preprocess(batch.observations)
        self.model(x)
        activation = self.activations
        return activation.view(-1, 512)

    def fit(self, data_module: RLDataModule, trainer_cfg: dict, callback_cfg: dict) -> None:
        latent_features = []
        train_loader = data_module.get_dataloader("train", device=self.device)
        for batch in tqdm(train_loader):
            z = self._extract_features(batch).cpu().numpy()
            latent_features.append(z)

        self.knn.fit(np.concatenate(latent_features, axis=0))
