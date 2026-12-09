# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------
import matplotlib.pyplot as plt
import numpy as np
import torch


def plot_episode(ep_values: np.ndarray, title=""):
    with plt.style.context("seaborn-v0_8-whitegrid"):
        with plt.rc_context({"font.size": 5}):
            assert ep_values.ndim == 2
            n_axes = ep_values.shape[1]
            fig, axes = plt.subplots(n_axes, 1, figsize=(3, n_axes))
            fig.suptitle(title, fontsize=10)
            fig.tight_layout(rect=[0, 0, 1, 0.98])
            if n_axes == 1:
                axes = [axes]
            for i in range(n_axes):
                axes[i].plot(ep_values[:, i])
                axes[i].set_title(f"Axis {i}")
            return fig


def plot_img_targets_predictions(targets: torch.Tensor, predictions: torch.Tensor):
    def _compute_delta_img(img_1, img_2, threshold=0.1):
        difference = torch.abs(img_1 - img_2)
        mask = difference.sum(1) > threshold
        delta_img = torch.zeros_like(img_1)
        delta_img[:, 0] += mask  # add to red channel
        return delta_img

    assert len(targets) == len(predictions)
    assert targets.ndim == predictions.ndim == 4  # (T, C, H, W)
    assert predictions.shape == targets.shape
    assert predictions.shape[1] == 3  # RGB images
    delta_img = _compute_delta_img(targets, predictions)

    fig, axs = plt.subplots(len(targets), 3, figsize=(3, len(targets)), tight_layout=True)
    for i in range(len(targets)):
        axs[i, 0].set_title(f"step {i}", fontsize=5)
        axs[i, 0].imshow(targets[i].permute(1, 2, 0))
        axs[i, 0].axis("off")
        axs[i, 1].imshow(predictions[i].permute(1, 2, 0))
        axs[i, 1].axis("off")
        axs[i, 2].imshow(delta_img[i].permute(1, 2, 0))
        axs[i, 2].axis("off")

    return fig


def denormalize_images(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    assert x.dtype == torch.float32
    # assert -5 < x.min() < x.max() < 5, "Input tensor seems to be out of normalized range."
    dnormed = x * (std + 1e-8) + mean
    clamped = torch.clamp(dnormed, 0.0, 1.0)
    return clamped
