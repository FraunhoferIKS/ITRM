# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------
import logging
from collections import defaultdict
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch import optim
from torch.utils.data import DataLoader

from anomrl.algos.models.base_module import BaseModule
from anomrl.algos.trainers import loggers
from anomrl.algos.trainers.callbacks import BaseCallback, CompositeCallback

logger = logging.getLogger(__name__)


class TorchTrainer:
    def __init__(
        self,
        max_epochs: int,
        log_dir: str | Path | None = None,
        optimizer_cfg: dict = {},
        val_every_n_epochs=1,
        callbacks: list[BaseCallback] | None = None,
        log_csv: bool = True,
        log_mlflow: bool = True,
        log_progress_bar: bool = True,
        save_val_checkpoints: bool = False,
        save_best_checkpoint: bool = False,
        save_last_checkpoint: bool = False,
    ):
        self.logger = logging.getLogger(__name__ + ".Trainer")
        if log_dir is not None:
            self.log_dir = Path(log_dir)
            self.checkpoint_dir = self.log_dir / "checkpoints"
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        else:
            assert not log_csv, "Cannot log to CSV without log_dir"
            assert not (save_best_checkpoint or save_last_checkpoint), "Cannot save checkpoints without log_dir"
        self.optimizer_cfg = optimizer_cfg
        self.max_epochs = max_epochs
        self.val_every_n_epochs = val_every_n_epochs
        if callbacks is None:
            callbacks = [BaseCallback()]
        self.callback = CompositeCallback(callbacks)
        self.setup_logger(log_csv, log_mlflow, log_progress_bar)
        self.save_val_checkpoints = save_val_checkpoints
        self.save_best_checkpoint = save_best_checkpoint
        self.save_last_checkpoint = save_last_checkpoint

    def setup_logger(self, log_csv, log_mlflow, log_progress_bar):
        _loggers = []

        if log_csv:
            _loggers.append(loggers.CSVLogger(f"{self.log_dir}/training_log.csv"))
        if log_progress_bar:
            _loggers.append(loggers.ProgressBarLogger(total=self.max_epochs))
        if log_mlflow:
            _loggers.append(loggers.MLFlowLogger())

        self.train_logger = loggers.CompositeLogger(_loggers)

    def train_epoch(self, model: BaseModule, data_loader: DataLoader, optimizer: optim.Optimizer, epoch: int) -> float:
        model.train()
        loss_dict = defaultdict(list)

        for batch in data_loader:
            optimizer.zero_grad()
            ret = model.training_step(batch)

            if isinstance(ret, torch.Tensor):
                loss = ret
            else:
                assert isinstance(ret["loss"], torch.Tensor), "dict must contain 'loss' Tensor"
                loss = ret["loss"]

            loss.backward()
            optimizer.step()

            if isinstance(ret, torch.Tensor):
                loss_dict["loss"].append(loss.item())
            else:
                for k, v in ret.items():
                    loss_dict[k].append(v.item())

        loss_dict = {f"train/{k}": np.mean(v).item() for k, v in loss_dict.items()}
        self.train_logger.log_metrics(loss_dict, step=epoch, pbar=True)
        return loss_dict["train/loss"]

    @torch.no_grad()
    def val_epoch(self, model: BaseModule, data_loader, epoch: int) -> float:
        model.eval()
        loss_dict = defaultdict(list)
        for batch in data_loader:
            ret = model.validation_step(batch)
            if isinstance(ret, torch.Tensor):
                loss_dict["loss"].append(ret.item())
            else:
                for k, v in ret.items():
                    loss_dict[k].append(v.item())

        loss_dict = {f"val/{k}": np.mean(v).item() for k, v in loss_dict.items()}
        self.train_logger.log_metrics(loss_dict, step=epoch, pbar=True)
        self.callback.on_val_epoch_end(_locals=locals())
        return loss_dict["val/loss"]

    def fit(self, model: BaseModule, train_loader: DataLoader, val_loader: DataLoader | None = None):
        self.val_loss = float("inf")
        self.best_val_loss = float("inf")
        optimizer, scheduler = self.configure_optimizers(model, **self.optimizer_cfg)

        for epoch in range(1, self.max_epochs + 1):
            # validate before training
            if val_loader and (epoch == 1):
                self.val_loss = self.val_epoch(model, val_loader, epoch)

            self.train_loss = self.train_epoch(model, train_loader, optimizer, epoch)

            if val_loader and (epoch % self.val_every_n_epochs == 0):
                self.val_loss = self.val_epoch(model, val_loader, epoch)

            scheduler.step()
            self.last_lr = scheduler.get_last_lr()[0]
            self.train_logger.log_metrics({"train/lr": self.last_lr}, step=epoch, pbar=True)

            self.save_checkpoints(model, epoch)

        if self.save_best_checkpoint:
            model.load_state_dict(torch.load(self.best_model_path, map_location="cpu", weights_only=True))

    def save_checkpoints(self, model: BaseModule, epoch: int):
        if self.save_val_checkpoints and (epoch % self.val_every_n_epochs == 0):
            epoch_model_path = self.checkpoint_dir / f"epoch_{epoch:04d}_model.pt"
            torch.save(model.state_dict(), epoch_model_path)
            self.logger.info(f"Saved model checkpoint for epoch {epoch} to {epoch_model_path}")

        if self.save_best_checkpoint and (self.val_loss < self.best_val_loss):
            self.best_val_loss = self.val_loss
            self.best_model_path = self.checkpoint_dir / "best_model.pt"
            torch.save(model.state_dict(), self.best_model_path)
            self.logger.info(f"Saved best model checkpoint to {self.best_model_path}")

        if self.save_last_checkpoint and epoch == self.max_epochs:
            self.last_model_path = self.checkpoint_dir / "last_model.pt"
            torch.save(model.state_dict(), self.last_model_path)
            self.logger.info(f"Saved last model checkpoint to {self.last_model_path}")

    def configure_optimizers(
        self,
        model,
        lr: float = 0.001,
        weight_decay: float = 1e-6,
        warmup_epochs: int = 0,
        lr_schedule: str = "None",
        exp_gamma: float = 0.99,
        cosine_T_0: int = 10,
        cosine_T_mult: int = 2,
        plateau_mode: Literal["min", "max"] = "min",
        plateau_factor: float = 0.1,
        plateau_patience: int = 10,
    ):
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

        if lr_schedule == "None":
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: 1.0)

        elif lr_schedule == "constant":
            scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=0.1, total_iters=20)

        elif lr_schedule == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                optimizer, T_0=cosine_T_0, T_mult=cosine_T_mult
            )

        elif lr_schedule == "exponential":
            scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=exp_gamma)

        elif lr_schedule == "plateau":
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode=plateau_mode, factor=plateau_factor, patience=plateau_patience
            )

        else:
            raise ValueError(f"Unsupported lr_schedule: {lr_schedule}")

        if warmup_epochs > 0:
            warmup_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: (epoch + 1) / warmup_epochs)
            schedulers = [warmup_scheduler, scheduler]
            scheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer, schedulers=schedulers, milestones=[warmup_epochs]
            )

        return optimizer, scheduler
