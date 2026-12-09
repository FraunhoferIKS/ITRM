# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------
import faiss
import numpy as np
import timm
import torch
from rldata.data_modules import RLDataModule
from rldata.data_types import RLBatch
from sklearn.neighbors import NearestNeighbors
from torchvision import transforms
from tqdm import tqdm

from anomrl.algos.detectors.base_detector import BaseDetector


class FaissIndex:
    def __init__(self, D, n_centroids=512, n_subquantizers=64, n_bits_per_subvec=8):
        self.index = faiss.IndexIVFPQ(faiss.IndexFlatL2(D), D, n_centroids, n_subquantizers, n_bits_per_subvec)

    def fit(self, x: np.ndarray):
        self.index.train(x)  # type: ignore
        self.index.add(x)  # type: ignore

    def search(self, queries: np.ndarray, k: int):
        d, i = self.index.search(queries, k)  # type: ignore
        return d, i


class DinoPatchDetector(BaseDetector):
    def __init__(self, model_name: str = "vit_small_patch16_224.dino", device="cuda", **kwargs):
        super().__init__(device=device, **kwargs)
        self.n_patch = 196  # for vit_small_patch16_224
        self.d_patch = 384

        self.model = timm.create_model(model_name, pretrained=True)
        self.model.eval()
        self.model = self.model.to(self.device)
        self.index = FaissIndex(D=self.d_patch)
        self.knn = NearestNeighbors(n_neighbors=1)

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

    @torch.no_grad()
    def _get_patches(self, x) -> np.ndarray:
        x = self._preprocess(x)
        tokens = self.model.forward_features(x)
        patch_tokens = tokens[:, 1:, :]  # exclude CLS token
        return patch_tokens.flatten(0, 1).cpu().numpy().astype(np.float32)

    def fit(self, data_module: RLDataModule, trainer_cfg: dict, callback_cfg: dict) -> None:
        memory_bank = []
        train_loader = data_module.get_dataloader("train", device=self.device)
        for batch in tqdm(train_loader):
            patches = self._get_patches(batch.observations)
            memory_bank.append(patches)
        memory_bank = np.concatenate(memory_bank, axis=0).astype(np.float32)
        self.index.fit(memory_bank)

    def _compute_scores(self, patches: np.ndarray) -> np.ndarray:
        D, _ = self.index.search(patches, 1)
        min_dists = D.reshape(-1, self.n_patch)  # [B*T, n_patch]
        scores = min_dists.max(-1)  # [B*T, 1]
        return scores

    def _predict_scores(self, batch: RLBatch) -> np.ndarray:
        B, T, *_ = batch.observations.shape
        patches = self._get_patches(batch.observations)  # [B*T, n_patch, d_patch]
        s = self._compute_scores(patches)  # [B*T, 1]
        scores = s.reshape(B, T)
        return scores
