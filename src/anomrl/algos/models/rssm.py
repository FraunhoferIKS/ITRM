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
import torch.nn as nn

from anomrl.algos.models import dist_utils
from anomrl.algos.models.core_models import build_ffn


class RSSM(nn.Module):
    """
    Recurrent State-Space Model (RSSM) for World Models. Combines a recurrent, transition and representation model.

    Args:
        action_size: The size of the action space.
        distribution_type (optional): The type of distribution for the stochastic state. Can be "normal" | "categorical"
        deterministic_size (optional): The size of the deterministic state.
        distribution_size (optional): The base size for the stochastic state distribution.
        activation (optional): The activation function to use (e.g., "ELU", "ReLU").
        recurrent_hidden_size (optional): Hidden size for the recurrent model's linear layer.
        transition_hidden_size (optional): Hidden size for the transition model's neural network.
        transition_num_layers (optional): Number of layers for the transition model's neural network.
        representation_hidden_size (optional): Hidden size for the representation model's neural network.
        representation_num_layers (optional): Number of layers for the representation model's neural network.
        embed_obs_size (optional): The size of the embedded observation from the Encoder.
    """

    def __init__(
        self,
        action_size: int,
        distribution_type: Literal["normal", "categorical"] = "normal",
        deterministic_size: int = 200,
        distribution_size: int = 50,
        activation: str = "ELU",
        recurrent_hidden_size: int = 400,
        transition_hidden_size: int = 100,
        transition_num_layers: int = 1,
        representation_hidden_size: int = 100,
        representation_num_layers: int = 1,
        embed_obs_size: int = 1024,
    ):
        super().__init__()

        if distribution_type == "categorical":
            self.stochastic_size = distribution_size * distribution_size
        else:
            self.stochastic_size = distribution_size

        self.distribution_type = distribution_type
        self.distribution_size = distribution_size
        self.embed_obs_size = embed_obs_size
        self.deterministic_size = deterministic_size

        # Initialize the Recurrent Model (GRUCell)
        self.recurrent_model = RecurrentModel(
            action_size=action_size,
            deterministic_size=deterministic_size,
            stochastic_size=self.stochastic_size,
            hidden_size=recurrent_hidden_size,
            activation=activation,
        )
        # Initialize the Transition Model (predicts prior stochastic state)
        self.transition_model = TransitionModel(
            input_size=deterministic_size,
            distribution_type=distribution_type,
            distribution_size=distribution_size,
            hidden_size=transition_hidden_size,
            num_layers=transition_num_layers,
            activation=activation,
        )
        # Initialize the Representation Model (infers posterior stochastic state)
        self.representation_model = RepresentationModel(
            input_size=deterministic_size + embed_obs_size,
            distribution_type=distribution_type,
            distribution_size=distribution_size,
            hidden_size=representation_hidden_size,
            num_layers=representation_num_layers,
            activation=activation,
        )

    def stochastic_init(self, batch_size: int) -> torch.Tensor:
        return torch.zeros(batch_size, self.stochastic_size)

    def hidden_init(self, batch_size: int) -> torch.Tensor:
        return torch.zeros(batch_size, self.deterministic_size)


class RecurrentModel(nn.Module):
    """
    Recurrent model within the RSSM, responsible for updating the deterministic state
    based on the previous deterministic state, embedded stochastic state, and action.

    Args:
        action_size: The size of the action space.
        deterministic_size: The size of the deterministic state.
        stochastic_size: The size of the stochastic state.
        hidden_size: The hidden size of the linear layer before the GRUCell.
        activation: The name of the activation function to use (e.g., "ELU", "ReLU").
    """

    def __init__(
        self, action_size: int, deterministic_size: int, stochastic_size: int, hidden_size: int, activation: str
    ):
        super().__init__()

        self.deterministic_size = deterministic_size
        self.activation = getattr(nn, activation)()
        self.linear = nn.Linear(stochastic_size + action_size, hidden_size)
        self.recurrent = nn.GRUCell(hidden_size, deterministic_size)

    def forward(self, embedded_state: torch.Tensor, action: torch.Tensor, deterministic: torch.Tensor) -> torch.Tensor:
        x = torch.cat((embedded_state, action), 1)
        x = self.activation(self.linear(x))
        x = self.recurrent(x, deterministic)
        return x


class StochasticModel(nn.Module):
    """
    Base class for models that predict a stochastic state distribution (either normal or categorical).
    This class is used by both `TransitionModel` and `RepresentationModel`.

    Args:
        input_size: The size of the input to the model's neural network.
        distribution_type: ("normal" or "categorical").
        distribution_size: For "normal", this is the number of dimensions for mean/std.
                           For "categorical", this is the number of categories (where the total stochastic size is
                                 `distribution_size * distribution_size`).
        hidden_size: The hidden size of the neural network.
        num_layers: The number of layers in the neural network.
        activation: The name of the activation function to use (e.g., "ELU", "ReLU").
    """

    def __init__(
        self,
        input_size: int,
        distribution_type: str,
        distribution_size: int,
        hidden_size: int,
        num_layers: int,
        activation: str,
    ):
        super().__init__()
        self.distribution_type = distribution_type
        self.distribution_size = distribution_size
        if distribution_type == "normal":
            output_size = distribution_size * 2
        elif distribution_type == "categorical":
            output_size = distribution_size * distribution_size
        else:
            raise ValueError(f"Unsupported distribution type: {distribution_type}. Must be 'normal' or 'categorical'.")

        self.network = build_ffn(input_size, output_size, (hidden_size,) * num_layers, activation)

    def _forward(self, x: torch.Tensor) -> tuple[torch.distributions.Distribution, torch.Tensor]:
        x = self.network(x)

        if self.distribution_type == "normal":
            dist = dist_utils.create_normal_dist(x, event_shape=1)
        else:
            logits = x.reshape(x.shape[0], self.distribution_size, self.distribution_size)
            dist = dist_utils.create_categorical_dist(logits, event_shape=1)

        sample = dist.rsample()  # Sample from the distribution using the reparameterization trick
        sample = sample.reshape(x.shape[0], -1)  # Reshape the sample to the expected stochastic size
        return dist, sample


class TransitionModel(StochasticModel):
    """
    Predicts the prior stochastic state distribution given the deterministic state.
    This model acts as the "dynamics" or "world model" component, predicting the
    next stochastic state from the current deterministic state.
    """

    def forward(self, deterministic: torch.Tensor) -> tuple[torch.distributions.Distribution, torch.Tensor]:
        return self._forward(deterministic)


class RepresentationModel(StochasticModel):
    """
    Predicts the posterior stochastic state distribution given the embedded observation
    and the deterministic state.
    """

    def forward(
        self, embedded_observation: torch.Tensor, deterministic: torch.Tensor
    ) -> tuple[torch.distributions.Distribution, torch.Tensor]:
        x = torch.cat((embedded_observation, deterministic), 1)
        return self._forward(x)
