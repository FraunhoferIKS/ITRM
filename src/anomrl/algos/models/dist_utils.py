# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------
import torch
import torch.distributions as td
import torch.nn as nn
import torch.nn.functional as F


def create_normal_dist(
    x: torch.Tensor,
    event_shape: int = 1,
    std: torch.Tensor | float | None = None,
    init_std: float = 0,
    min_std: float = 0.1,
) -> td.Independent:
    """
    Creates a Normal distribution from the given input tensor.

    Args:
        x: The input tensor. If `std` is None, `x` is split into mean and std components.
        std: Standard deviation tensor. If provided, `x` is treated as the mean.
        init_std: Initial standard deviation offset applied before softplus activation.
        min_std: Minimum standard deviation to ensure numerical stability.
        event_shape: If specified, the distribution is converted into an independent distribution with this event shape.
    Returns:
        dist: Independent Normal distribution.
    """
    if std is None:
        mean, std = torch.chunk(x, 2, -1)
        std = F.softplus(std + init_std) + min_std
    else:
        mean = x
    dist = td.Normal(mean, std)
    dist = td.Independent(dist, event_shape)
    return dist


def create_categorical_dist(x, event_shape: int):
    return td.Independent(td.OneHotCategoricalStraightThrough(logits=x), event_shape)


def safe_kl_divergence(dist_a: td.Independent, dist_b: td.Independent, epsilon=1e-8):
    if isinstance(dist_a.base_dist, td.Normal):
        return td.kl.kl_divergence(dist_a, dist_b)

    elif isinstance(dist_a.base_dist, td.OneHotCategorical):
        # Add small epsilon to avoid log(0) or division by zero
        p_probs = dist_a.base_dist.probs + epsilon
        q_probs = dist_b.base_dist.probs + epsilon

        # Normalize to ensure valid distributions
        p_probs = p_probs / p_probs.sum()
        q_probs = q_probs / q_probs.sum()

        p = td.Independent(td.OneHotCategorical(probs=p_probs), 1)
        q = td.Independent(td.OneHotCategorical(probs=q_probs), 1)

        return td.kl.kl_divergence(p, q)

    else:
        raise ValueError(
            f"Unsupported distribution: {type(dist_a.base_dist)}. Only Normal and OneHotCategorical are supported."
        )


def detach_dist(dist: td.Independent) -> td.Independent:
    """Detaches the distribution from the computation graph."""
    if isinstance(dist.base_dist, td.Normal):
        means = dist.base_dist.mean.detach()
        stds = dist.base_dist.scale.detach()
        return create_normal_dist(means, std=stds, event_shape=1)
    elif isinstance(dist.base_dist, td.OneHotCategorical):
        logits = dist.base_dist.logits.detach()
        return create_categorical_dist(logits, event_shape=1)
    else:
        raise ValueError(f"Unsupported distribution type: {type(dist.base_dist)}")


def stack_dist(dists: list[td.Independent], dim: int = 1) -> td.Independent:
    """Stacks a list of distributions into a single distribution."""
    if isinstance(dists[0].base_dist, td.Normal):
        means = torch.stack([d.base_dist.mean for d in dists], dim=dim)
        stds = torch.stack([d.base_dist.scale for d in dists], dim=dim)
        return create_normal_dist(means, std=stds, event_shape=1)
    elif isinstance(dists[0].base_dist, td.OneHotCategorical):
        logits = torch.stack([d.base_dist.logits for d in dists], dim=dim)
        return create_categorical_dist(logits, event_shape=1)
    else:
        raise ValueError(f"Unsupported distribution type: {type(dists[0])}")


def distribution_mean(dist: td.Distribution) -> torch.Tensor:
    """returns the mean /mode of a distribution"""
    base = getattr(dist, "base_dist", None)
    if isinstance(base, td.Normal):
        return base.mean
    else:
        return dist.mode.flatten(-2, -1)
