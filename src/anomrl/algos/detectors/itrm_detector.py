# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------
from typing import Literal

import numpy as np
import torch
import torch.distributions as td
import torch.nn.functional as F

from anomrl.algos.detectors.base_detector import TorchModelDetector
from anomrl.algos.models import dist_utils
from anomrl.algos.models.itrm import Itrm, TOutput
from rldata.data_modules import RLDataModule
from rldata.data_types import RLBatch


def pairwise_l1(mu_q, mu_b):
    # mu_q: (M,D), mu_b: (N,D)
    return torch.cdist(mu_q, mu_b, p=1)


def pairwise_l2(mu_q, mu_b):
    # mu_q: (M,D), mu_b: (N,D)
    return torch.cdist(mu_q, mu_b, p=2)


def pairwise_cosine(mu_q, mu_b, eps=1e-8):
    mu_qn = mu_q / (mu_q.norm(dim=1, keepdim=True) + eps)
    mu_bn = mu_b / (mu_b.norm(dim=1, keepdim=True) + eps)
    return 1.0 - (mu_qn @ mu_bn.T)


def pairwise_mahalanobis(mu_q, mu_b, var_global, eps=1e-8):
    # global diagonal Mahalanobis
    inv_std = 1.0 / torch.sqrt(torch.clamp(var_global, min=eps))
    return torch.cdist(mu_q * inv_std, mu_b * inv_std, p=2)


class ItrmDetector(TorchModelDetector):
    model_class = Itrm
    model: Itrm

    def __init__(
        self,
        latent_feature: Literal["posterior", "prior", "hidden", "combined"] = "prior",
        rollout_type: Literal["stochastic", "deterministic"] = "deterministic",
        n_neighbors: int = 1,
        metric: Literal["l1", "l2", "cosine", "mahalanobis"] = "l2",
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.rollout_type = rollout_type
        self.latent_feature = latent_feature
        self.n_neighbors = n_neighbors
        self.metric = metric

    @torch.no_grad()
    def _predict_scores(self, batch: RLBatch):
        pred = self.model.predict_step(batch, rollout_type=self.rollout_type)
        scores = self._score_fn(batch, pred)
        return scores

    def _get_dist_features(self, _batch: RLBatch, predictions: TOutput) -> torch.Tensor:
        if self.rollout_type == "stochastic":
            key = {"hidden": "hidden_states", "posterior": "posteriors", "prior": "priors"}[self.latent_feature]
            return predictions[key]  # (B,T,D)

        if self.latent_feature == "hidden":
            return predictions["hidden_states"]

        if self.latent_feature == "combined":
            return torch.cat(
                [predictions["hidden_states"], dist_utils.distribution_mean(predictions["prior_dist"])], dim=-1
            )

        if self.latent_feature == "posterior":
            return dist_utils.distribution_mean(predictions["posterior_dist"])

        if self.latent_feature == "prior":
            return dist_utils.distribution_mean(predictions["prior_dist"])
        else:
            raise ValueError(f"Unknown latent_feature: {self.latent_feature}")

    @torch.no_grad()
    def post_train(self, data_module: RLDataModule) -> None:
        bank = []
        for batch in data_module.get_dataloader("train", device=self.device, shuffle=False):
            preds = self.model.predict_step(batch, rollout_type=self.rollout_type)
            mu = self._get_dist_features(batch, preds)
            bank.append(mu.flatten(0, 1))
        self.bank = torch.cat(bank, dim=0)

    @torch.no_grad()
    def _score_fn(self, batch: RLBatch, predictions: TOutput) -> np.ndarray:
        """
        Expects:
        - self.mu_bank: (N,D)
        - self.sig_bank: (N,D)
        - self.metric in {"l2","cosine","wasserstein","sym_kl","mahalanobis"}
        - self.k (int)
        - self.eps (float)
        - (optional) self.var_global: (D,) for mahalanobis whitening; if missing we derive from bank.

        Returns:
        - score: (B,T) numpy array
        """

        mu = self._get_dist_features(batch, predictions)
        B, T, D = mu.shape
        M = B * T

        # Flatten queries
        mu_q = mu.reshape(M, D)
        # sig_q = sig.reshape(M, D)

        device = mu_q.device
        mu_b = self.bank.to(device)

        # ----- metric -----
        if self.metric == "l2":
            d = pairwise_l2(mu_q, mu_b)

        elif self.metric == "l1":
            d = pairwise_l1(mu_q, mu_b)

        elif self.metric == "cosine":
            d = pairwise_cosine(mu_q, mu_b)

        elif self.metric == "mahalanobis":
            if not hasattr(self, "var_global") or self.var_global is None:
                self.var_global = torch.clamp(self.bank.var(dim=0), min=1e-8)
            d = pairwise_mahalanobis(mu_q, mu_b, self.var_global)

        else:
            raise ValueError(f"Unknown metric: {self.metric}")

        # ----- kNN aggregation -----
        kk = min(self.n_neighbors, d.shape[1])
        knn_d, _ = torch.topk(d, k=kk, largest=False, dim=1)
        score = knn_d.mean(dim=1)

        return score.reshape(B, T).cpu().numpy()


class ItrmRecon(TorchModelDetector):
    model_class = Itrm
    model: Itrm

    def __init__(self, rollout_type: Literal["stochastic", "deterministic"] = "deterministic", **kwargs):
        super().__init__(**kwargs)
        self.rollout_type = rollout_type

    def post_train(self, data_module: RLDataModule) -> None:
        return super().post_train(data_module)

    @torch.no_grad()
    def _predict_scores(self, batch: RLBatch):
        pred = self.model.predict_step(batch, rollout_type=self.rollout_type)
        img_pred = pred["recon_obs"]
        scores = F.mse_loss(img_pred, batch.next_observations, reduction="none").mean(dim=[2, 3, 4])
        return scores.cpu().numpy()


class ItrmKLD(TorchModelDetector):
    model_class = Itrm
    model: Itrm

    def __init__(self, rollout_type: Literal["stochastic", "deterministic"] = "deterministic", **kwargs):
        super().__init__(**kwargs)
        self.rollout_type = rollout_type

    def post_train(self, data_module: RLDataModule) -> None:
        return super().post_train(data_module)

    @torch.no_grad()
    def _predict_scores(self, batch: RLBatch):
        pred = self.model.predict_step(batch, rollout_type=self.rollout_type)
        kld = dist_utils.safe_kl_divergence(pred["posterior_dist"], pred["prior_dist"])

        return kld.cpu().numpy()
