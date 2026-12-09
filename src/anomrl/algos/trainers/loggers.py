# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------
import csv
import logging
import os
from abc import ABC, abstractmethod
from pathlib import Path

import mlflow
from tqdm import tqdm


class AbstractLogger(ABC):
    @abstractmethod
    def log_metric(self, key: str, value: float, step: int, **kwargs) -> None:
        raise NotImplementedError

    @abstractmethod
    def log_params(self, params: dict) -> None:
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        raise NotImplementedError

    def log_metrics(self, metrics: dict, step: int, **kwargs) -> None:
        for key, value in metrics.items():
            self.log_metric(key, value, step, **kwargs)


class CSVLogger(AbstractLogger):
    def __init__(self, filename: str, fieldnames: list | None = None) -> None:
        self.filename = Path(filename)
        assert not self.filename.exists(), f"Log file {self.filename} already exists."
        self.fieldnames = fieldnames or ["step", "key", "value"]
        self.filename.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(self.filename, mode="w", newline="")
        self.writer = csv.DictWriter(self.file, fieldnames=self.fieldnames)
        self.writer.writeheader()

    def log_metric(self, key: str, value: float, step: int, **kwargs) -> None:
        self.writer.writerow({"step": step, "key": key, "value": value})
        self.file.flush()

    def log_params(self, params: dict) -> None:
        pass

    def close(self) -> None:
        self.file.close()


class MLFlowLogger(AbstractLogger):
    def __init__(self) -> None:
        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI"))
        logger = logging.getLogger(__name__ + ".MLFlowLogger")
        self.active_run = mlflow.active_run()
        if self.active_run is None:
            logger.info("No active mlflow run found, starting a new run.")
            self.active_run = mlflow.start_run()
            logger.info(f"Started new mlflow run with id: {self.active_run.info.run_id}")
            logger.info(f"Experiment id: {self.active_run.info.experiment_id}")
            logger.info(f"Experiment name: {mlflow.get_experiment(self.active_run.info.experiment_id).name}")
            logger.info(f"Tracking URI: {mlflow.get_tracking_uri()}")
        self.run_id = self.active_run.info.run_id

    def log_metric(self, key: str, value: float, step: int, **kwargs) -> None:
        mlflow.log_metric(key, value, step, run_id=self.run_id)

    def log_params(self, params: dict) -> None:
        mlflow.log_params(params, run_id=self.run_id)

    def close(self) -> None:
        mlflow.end_run()


class ProgressBarLogger(AbstractLogger):
    def __init__(self, total: int) -> None:
        self._postfix_dict = {}
        self.total = total

    def log_metric(self, key: str, value: float, step: int, pbar=False, **kwargs) -> None:
        if pbar:
            if not hasattr(self, "pbar"):
                self.pbar = tqdm(total=self.total)

            self._postfix_dict[key] = round(value, 6)
            self.pbar.set_postfix(self._postfix_dict)
            if self.pbar.n < step:
                self.pbar.update(step - self.pbar.n)

    def log_params(self, params: dict) -> None:
        pass

    def close(self) -> None:
        self.pbar.close()


class CompositeLogger(AbstractLogger):
    def __init__(self, loggers: list) -> None:
        self.loggers = loggers

    def log_metric(self, key: str, value: float, step: int, **kwargs) -> None:
        for logger in self.loggers:
            logger.log_metric(key, value, step, **kwargs)

    def log_metrics(self, metrics: dict, step: int, **kwargs) -> None:
        for logger in self.loggers:
            logger.log_metrics(metrics, step, **kwargs)

    def log_params(self, params: dict) -> None:
        for logger in self.loggers:
            logger.log_params(params)

    def close(self) -> None:
        for logger in self.loggers:
            logger.close()
