# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------
import mlflow
import numpy as np

from anomrl.common.plot_utils import denormalize_images, plot_img_targets_predictions


class BaseCallback:
    """Base class for all Callbacks."""

    def __init__(self, **kwargs):
        super().__init__()

    def on_val_epoch_end(self, _locals, **kwargs) -> None:
        """Called at the end of an epoch."""
        pass


class CompositeCallback(BaseCallback):
    """A callback that combines multiple callbacks."""

    def __init__(self, callbacks: list[BaseCallback]):
        super().__init__()
        self.callbacks = callbacks

    def on_val_epoch_end(self, _locals, **kwargs) -> None:
        for callback in self.callbacks:
            if hasattr(callback, "on_val_epoch_end"):
                callback.on_val_epoch_end(_locals, **kwargs)


class PlotImagePredictionsCallback(BaseCallback):
    """A callback to handle detector-specific events."""

    def __init__(self, _locals, **kwargs):
        super().__init__()

    def on_val_epoch_end(self, _locals, **kwargs) -> None:
        """Called at the end of an epoch to perform any detector-specific updates."""
        # Example: You might want to update the detector's state or log metrics here

        epoch = _locals["epoch"]
        model = _locals["model"]
        batch = _locals["batch"]
        data_loader = _locals["data_loader"]
        pred_img = model.predict_img(batch)[0, :10]
        gt_img = batch.observations[0, :10]

        obs_mean = data_loader.collate_fn.transforms["observations"].loc
        obs_std = data_loader.collate_fn.transforms["observations"].scale

        gt_img_denorm = denormalize_images(gt_img, obs_mean, obs_std).cpu()
        pred_img_denorm = denormalize_images(pred_img, obs_mean, obs_std).cpu()

        fig = plot_img_targets_predictions(gt_img_denorm, pred_img_denorm)
        mlflow.log_figure(fig, f"image_predictions_{epoch:04d}.png")


def build_callbacks(cfg: dict) -> list[BaseCallback]:
    cb_list = []
    for cb_name, cb_params in cfg.items():
        cb_class = globals()[cb_name]
        cb_list.append(cb_class(**cb_params))
    return cb_list
