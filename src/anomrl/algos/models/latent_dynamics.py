# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------
from typing import Any, Literal, overload

import torch
from rldata.data_types import RLBatch
from torch import nn

from anomrl.algos.models.autoencoders import PredAutoEncoder


class LatentDynamicsModel(PredAutoEncoder):
    def _init_net(self, net_cfg=None):
        super()._init_net(**(net_cfg or {}))
        n_actions = self.action_shape[0]
        n_features = self.ae.embed_size
        self.latent_model = self.layers = nn.Sequential(
            nn.Linear(n_features + n_actions, 512),
            nn.ReLU(),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, n_features),
        )

    def _forward(self, batch: RLBatch):
        obs = obs = self._process_observations(batch)
        BS, C, H, W = obs.shape
        obs = obs.view(BS, C, H, W)
        acs = batch.actions.view(BS, -1)
        z = self.ae.encoder(obs)
        z_prime = self.latent_model(torch.cat([z, acs], dim=1))
        o_prime = self.ae.decoder(z_prime)
        o_prime = o_prime.view(BS, C, H, W)
        predictions = self._process_predictions(batch, o_prime)
        return predictions, (z, z_prime)


class LatentRecurrentDynamicsModel(LatentDynamicsModel):
    def _init_base_model(self, net_cfg=None):
        super()._init_net(**(net_cfg or {}))
        n_actions = self.action_shape[0]
        n_features = self.ae.n_features
        self.latent_model = self.layers = nn.LSTM(
            input_size=n_features + n_actions,
            hidden_size=n_features,
            num_layers=2,
            batch_first=True,
        )

    def _forward(self, batch: RLBatch):
        obs = obs = self._process_observations(batch)
        BS, C, H, W = obs.shape
        obs = obs.view(BS, C, H, W)
        acs = batch.actions.view(BS, -1)
        z = self.ae.encoder(obs)
        z_prime = self.latent_model(torch.cat([z, acs], dim=1))
        z_prime = z_prime.contiguous().view(BS, -1)
        o_prime = self.ae.decoder(z_prime)
        predictions = self._process_predictions(batch, o_prime)
        return predictions, (z, z_prime)
