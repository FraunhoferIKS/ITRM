# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------
from typing import Literal, TypedDict

import torch
import torch.distributions as td
import torch.nn.functional as F
from typing_extensions import override

from anomrl.algos.models import dist_utils
from anomrl.algos.models.base_module import BaseModule
from anomrl.algos.models.core_models import CnnDecoder, CnnEncoder
from anomrl.algos.models.rssm import RSSM
from rldata.data_types import RLBatch


class TOutput(TypedDict):
    recon_obs: torch.Tensor
    priors: torch.Tensor
    posteriors: torch.Tensor
    hidden_states: torch.Tensor
    prior_dist: td.Independent
    posterior_dist: td.Independent


class Itrm(BaseModule):
    def __init__(
        self,
        observation_shape: tuple[int, ...],
        action_shape: tuple[int, ...],
        rssm_cfg: dict | None = None,
        loss_cfg: dict | None = None,
        dbg_cfg: dict | None = None,
        **kwargs,
    ):
        super().__init__(observation_shape=observation_shape, action_shape=action_shape, **kwargs)

        rssm_cfg = rssm_cfg or {}
        self.loss_cfg = loss_cfg or {}
        self.dbg_cfg = dbg_cfg or {}

        H, W, C = observation_shape
        if rssm_cfg.get("embed_obs_size") == "auto":
            rssm_cfg["embed_obs_size"] = H * 2

        self.rssm = RSSM(action_shape[0], **rssm_cfg or {})
        self.encoder = CnnEncoder(img_shape=(C, H, W), embed_size=self.rssm.embed_obs_size)
        self.decoder = CnnDecoder(
            img_shape=(C, H, W),
            embed_size=self.rssm.stochastic_size + self.rssm.deterministic_size,
        )

    def _get_model_state(
        self,
        rollout_type: Literal["stochastic", "deterministic"],
        posterior_dist: td.Independent,
        posterior_sample: torch.Tensor,
    ):
        assert rollout_type in ["stochastic", "deterministic"], f"Unsupported rollout type: {rollout_type}"

        if rollout_type == "deterministic":
            model_state = dist_utils.distribution_mean(posterior_dist)

        elif rollout_type == "stochastic":
            model_state = posterior_sample

        else:
            raise ValueError(f"Unsupported rollout type: {rollout_type}")

        return model_state

    @override
    def forward(self, batch: RLBatch, rollout_type) -> TOutput:
        """
        rollout batch
        """

        B, T, C, H, W = batch.observations.shape

        model_state = self.rssm.stochastic_init(B).to(batch.observations.device)
        hidden = self.rssm.hidden_init(B).to(batch.observations.device)
        emb_obs = self.encoder(batch.next_observations.flatten(0, 1)).view(B, T, -1)

        priors = []
        posteriors = []
        hidden_states = []
        prior_dists = []
        posterior_dists = []
        states = []
        for t in range(T):
            hidden = self.rssm.recurrent_model(model_state, batch.actions[:, t], hidden)
            prior_dist, prior_sample = self.rssm.transition_model(hidden)
            posterior_dist, posterior_sample = self.rssm.representation_model(emb_obs[:, t], hidden)

            model_state = self._get_model_state(rollout_type, posterior_dist, posterior_sample)

            states.append(model_state)
            priors.append(prior_sample)
            posteriors.append(posterior_sample)
            hidden_states.append(hidden)
            prior_dists.append(prior_dist)
            posterior_dists.append(posterior_dist)

        hidden_states = torch.stack(hidden_states, dim=1)
        priors = torch.stack(priors, dim=1)
        posteriors = torch.stack(posteriors, dim=1)
        prior_dist = dist_utils.stack_dist(prior_dists, dim=1)
        posterior_dist = dist_utils.stack_dist(posterior_dists, dim=1)
        states = torch.stack(states, dim=1)
        dec_input = torch.cat([states, hidden_states], dim=-1).flatten(0, 1)
        recon_obs = self.decoder(dec_input).view(B, T, C, H, W)

        return {
            "recon_obs": recon_obs,
            "hidden_states": hidden_states,
            "priors": priors,
            "posteriors": posteriors,
            "prior_dist": prior_dist,
            "posterior_dist": posterior_dist,
        }

    def _compute_loss(self, batch: RLBatch, outputs: TOutput) -> tuple[torch.Tensor, ...]:
        recon_loss = F.mse_loss(outputs["recon_obs"], batch.next_observations, reduction="mean")
        kld_loss = self.kld_loss(
            prior_dist=outputs["prior_dist"], posterior_dist=outputs["posterior_dist"], **self.loss_cfg
        )
        total_loss = recon_loss + kld_loss
        return total_loss, recon_loss, kld_loss

    def kld_loss(
        self,
        prior_dist: td.Independent,
        posterior_dist: td.Independent,
        free_nats: float = 1.0,
        kl_balancing: bool = False,
        kl_balance_scale: float = 0.8,
        kl_loss_scale: float = 1.0,
    ) -> torch.Tensor:
        if kl_balancing:
            kl_lhs = torch.mean(dist_utils.safe_kl_divergence(dist_utils.detach_dist(posterior_dist), prior_dist))
            kl_rhs = torch.mean(dist_utils.safe_kl_divergence(posterior_dist, dist_utils.detach_dist(prior_dist)))
            if free_nats is not None:
                kl_lhs = torch.max(kl_lhs, torch.tensor(free_nats))
                kl_rhs = torch.max(kl_rhs, torch.tensor(free_nats))
            kl_loss = kl_balance_scale * kl_lhs + (1 - kl_balance_scale) * kl_rhs

        else:
            kl_loss = torch.mean(dist_utils.safe_kl_divergence(posterior_dist, prior_dist))

            kl_loss = torch.max(kl_loss, torch.tensor(free_nats))
        kl_loss = kl_loss_scale * kl_loss
        return kl_loss

    @override
    def training_step(self, batch: RLBatch) -> dict[str, torch.Tensor]:
        outputs = self.forward(batch, rollout_type="stochastic")
        total_loss, recon_loss, kld_loss = self._compute_loss(batch=batch, outputs=outputs)
        return {"loss": total_loss, "recon_loss": recon_loss, "kld_loss": kld_loss}

    @torch.no_grad()
    def validation_step(self, batch: RLBatch) -> dict[str, torch.Tensor]:
        outputs = self.forward(batch, rollout_type="stochastic")
        total_loss, recon_loss, kld_loss = self._compute_loss(batch=batch, outputs=outputs)
        return {"loss": total_loss, "recon_loss": recon_loss, "kld_loss": kld_loss}

    @torch.no_grad()
    def predict_step(self, batch: RLBatch, rollout_type) -> TOutput:  # type: ignore[reportIncompatibleMethodOverride]
        return self.forward(batch, rollout_type=rollout_type)

    @torch.no_grad()
    def predict_img(self, batch: RLBatch) -> torch.Tensor:
        outputs = self.forward(batch, rollout_type="stochastic")
        return outputs["recon_obs"]
