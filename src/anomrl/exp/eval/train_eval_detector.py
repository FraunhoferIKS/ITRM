# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------
import logging
import os
import random
from pathlib import Path

import dotenv
import hydra
import mlflow
import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

import anomrl.algos.detectors as detectors
from anomrl.algos.detectors.base_detector import BaseDetector
from anomrl.common import eval_utils, helpers, log_utils
from rldata.data_modules import RLDataModule

dotenv.load_dotenv(override=True)
if os.getenv("PROJECT_ROOT", "") == "":
    os.environ["PROJECT_ROOT"] = str(Path(__file__).resolve().parents[4])

logger = logging.getLogger(__name__)


def init_model_registry(registry_path: str) -> dict[str, Path]:
    model_registry_dir = Path(registry_path)
    model_registry_dir.mkdir(parents=True, exist_ok=True)
    model_registry = {}
    for path in model_registry_dir.rglob("*.pt"):
        model_id = path.stem
        model_registry[model_id] = path
    return model_registry


def init_data_modules(cfg: DictConfig) -> tuple[RLDataModule, RLDataModule]:
    train_data_module = RLDataModule(env_id=cfg.data.env_id, **cfg.data.train)
    test_data_module = RLDataModule(env_id=cfg.data.env_id, **cfg.data.test)
    return train_data_module, test_data_module


def _run_detector(detector: BaseDetector, dataloader, verbose=True) -> tuple[list[np.ndarray], list[np.ndarray]]:
    all_scores = []
    all_labels = []
    for batch in tqdm(dataloader, disable=not verbose):
        batch_scores = detector.predict_scores(batch)
        BS = batch_scores.shape[0]
        for i in range(BS):
            scores = torch.masked_select(torch.from_numpy(batch_scores[i]), batch.mask[i].bool())
            labels = torch.masked_select(batch.labels[i].cpu(), batch.mask[i].bool())
            assert scores.shape == labels.shape
            all_scores.append(scores.numpy())
            all_labels.append(labels.numpy())

    return all_scores, all_labels


def evaluate_detector_random_onset(detector: BaseDetector, data_module: RLDataModule):
    logger.info(f"Evaluating {detector.__class__.__name__} on {data_module.env_id}")
    logger.info("anomaly onset mode: random")

    val_scores, _ = _run_detector(detector, data_module.get_dataloader("val", device=detector.device))

    main_results = []
    raw_results = {"val_scores": val_scores, "anomaly_scores": {}, "anomaly_labels": {}}
    for split in data_module.anomaly_splits:
        anomaly_loader = data_module.get_dataloader(split, device=detector.device)
        anomaly_scores, anomaly_labels = _run_detector(detector, anomaly_loader)
        raw_results["anomaly_scores"][split] = anomaly_scores
        raw_results["anomaly_labels"][split] = anomaly_labels
        global_metrics = eval_utils.compute_global_metrics(y_true_list=anomaly_labels, y_score_list=anomaly_scores)
        local_metrics = eval_utils.compute_local_metrics(y_true_list=anomaly_labels, y_score_list=anomaly_scores)
        det_stats = {**global_metrics, **local_metrics}

        anomaly_type, anomaly_strength = split.split("-")
        env_meta = {"env_id": data_module.env_id, "anomaly_type": anomaly_type, "anomaly_strength": anomaly_strength}
        result = {**env_meta, **det_stats}
        logger.info(env_meta)
        logger.info(local_metrics)
        main_results.append(result)

    result_df = pd.DataFrame(main_results)
    return result_df, raw_results


def result_summary(df, metric="AUROC"):
    strengths = df["anomaly_strength"].unique().tolist()
    strength_results = {}
    for strength in strengths:
        strength_df = df[df["anomaly_strength"] == strength]
        strength_results[f"{strength} avg. {metric}"] = strength_df[metric].mean()

    return {f"avg. {metric}": df[metric].mean(), **strength_results}


def save_results(result_df, raw_results, metadata, save_dir, log_mlflow=True):
    save_dir.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(save_dir / "results.csv", index=False)
    helpers.save_pickle(raw_results, save_dir / "raw_results.pkl")
    helpers.save_yaml(metadata, save_dir / "metadata.yaml")

    summary = result_summary(result_df, metric="AUROC")
    logger.info(summary)
    logger.info("Results saved to: " + str(save_dir))
    if log_mlflow:
        mlflow.log_metrics(summary)
        mlflow.log_dict(summary, "summary.txt")
        mlflow.log_artifact(str(save_dir / "results.csv"))
        mlflow.log_artifact(str(save_dir / "metadata.yaml"))


def train_eval_detector(cfg: DictConfig) -> tuple[pd.DataFrame, dict]:
    train_data_module, test_data_module = init_data_modules(cfg)

    detector: BaseDetector = getattr(detectors, cfg.detector.cls)(
        **cfg.detector.cfg,
        observation_shape=test_data_module.observation_shape,
        action_shape=test_data_module.action_shape,
    )

    model_registry = init_model_registry(cfg.paths.model_registry)
    if cfg.load_model and cfg.tags.model_id in model_registry:
        logger.info(f"Model found, loaded model: {cfg.tags.model_id}")
        detector.load_model(model_registry[cfg.tags.model_id])

    else:
        logger.info(f"Training detector with model: {cfg.tags.model_id}")
        detector.fit(train_data_module, trainer_cfg=cfg.trainer, callback_cfg=cfg.callbacks)
        if cfg.save_model:
            logger.info(f"saved model {cfg.tags.model_id} at {cfg.paths.model_registry}")
            detector.save_model(Path(cfg.paths.model_registry, f"{cfg.tags.model_id}.pt"))

    logger.info("Running post-training")
    detector.post_train(train_data_module)

    if cfg.data.anomaly_onset == "start":
        raise NotImplementedError("Direct onset evaluation is currently not supported.")
    else:
        result_df, raw_results = evaluate_detector_random_onset(detector=detector, data_module=test_data_module)

    return result_df, raw_results


@hydra.main(config_path="cfgs", config_name="eval_detector", version_base=None)
def main(cfg: DictConfig):
    OmegaConf.resolve(cfg)
    with log_utils.log_stdout_stderr(Path(cfg.paths.logs), reraise=True):
        logger.info("Hydra config:")
        logger.info(OmegaConf.to_yaml(cfg))
        mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
        mlflow.set_experiment(experiment_name=cfg.tags.experiment_name)
        with mlflow.start_run(run_name=cfg.tags.run_name, parent_run_id=cfg.mlflow.parent_run_id) as run:
            logger.info(f"Started new run: {cfg.tags.experiment_name}/{run.info.run_name}({run.info.run_id})")
            mlflow.set_tags(cfg.tags)
            eval_utils.seed_everything(cfg.get("seed", 42))
            results_df, raw_results = train_eval_detector(cfg)
            save_results(
                result_df=results_df,
                raw_results=raw_results,
                metadata=cfg,
                save_dir=Path(cfg.paths.results),
                log_mlflow=True,
            )


if __name__ == "__main__":
    main()
