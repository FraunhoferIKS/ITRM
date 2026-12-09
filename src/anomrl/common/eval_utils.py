# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------
import random
from collections import defaultdict

import numpy as np
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, roc_auc_score, roc_curve


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def fpr_at_95_tpr(y_true, y_score):
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    try:
        return fpr[np.where(tpr >= 0.95)[0][0]]
    except IndexError:
        return 1.0


def compute_global_metrics(y_true_list, y_score_list):
    y_true_cat = np.concatenate(y_true_list)
    y_score_cat = np.concatenate(y_score_list)

    if len(np.unique(y_true_cat)) < 2:
        # AUROC/AUPR undefined if only one class present
        return {"GLOB_AUROC": np.nan, "GLOB_AUPR": np.nan, "GLOB_FPR95": np.nan}

    auroc = roc_auc_score(y_true_cat, y_score_cat)
    aupr = average_precision_score(y_true_cat, y_score_cat)
    fpr95 = fpr_at_95_tpr(y_true_cat, y_score_cat)

    return {"GLOB_AUROC": auroc, "GLOB_AUPR": aupr, "GLOB_FPR95": fpr95}


def compute_local_metrics(y_true_list, y_score_list):
    metrics = defaultdict(list)

    for y_true, y_score in zip(y_true_list, y_score_list):
        if len(np.unique(y_true)) < 2:
            # AUROC/AUPR undefined if only one class present
            continue
        metrics["AUROC"].append(roc_auc_score(y_true, y_score))
        metrics["AUPR"].append(average_precision_score(y_true, y_score))
        metrics["FPR95"].append(fpr_at_95_tpr(y_true, y_score))

    summary = {}
    for key, values in metrics.items():
        summary[key] = np.mean(values)
        summary[key + "_STD"] = np.std(values)

    return summary


def compute_static_thresholds(val_scores) -> dict:
    val_scores = np.concatenate(val_scores)
    mean = val_scores.mean()
    std = val_scores.std()
    return {
        "3sigma": mean + 3 * std,
        "95id": np.percentile(val_scores, 95),
        # "max": val_scores.max(),
    }


def compute_ema_thresholds(scores, beta=0.99, k=3.0, eps=1e-8):
    taus = []
    for ys in scores:
        ys = np.asarray(ys, float).ravel()
        if ys.size == 0:
            taus.append(ys.copy())
            continue

        tau = np.empty_like(ys)
        m = float(ys[0])
        v = 0.0

        # threshold for t=0 is necessarily a convention; this mirrors your behavior
        tau[0] = m + k * np.sqrt(v + eps)

        for t in range(1, len(ys)):
            # threshold based on previous state (predictive)
            tau[t] = m + k * np.sqrt(v + eps)

            x = float(ys[t])
            m_prev = m
            m = beta * m + (1 - beta) * x
            v = beta * v + (1 - beta) * (x - m_prev) ** 2

        taus.append(tau)
    return taus


def detection_timing_metrics_static(y_true, y_scores, threshold):
    """
    Conventions:
      - y_true[t] = 0 (normal), 1 (anomaly)
      - higher y_scores[t] => more anomalous
      - detection event: y_scores[t] > threshold

    Metrics:
      - delay: computed ONLY for detected anomalous episodes
      - miss rate: fraction of anomalous episodes never detected post-onset
      - early rate: fraction of anomalous episodes detected before onset
    """

    delays = []
    misses = 0
    early = 0
    n_anom = 0

    for yt, ys in zip(y_true, y_scores):
        yt = np.asarray(yt)
        ys = np.asarray(ys)

        # anomaly onset
        onset = np.where(yt == 1)[0]
        if len(onset) == 0:
            delays.append(np.nan)
            continue

        n_anom += 1
        t_onset = onset[0]

        det = np.where(ys > threshold)[0]  # detection time steps

        if len(det) == 0:  # no detection anywhere
            misses += 1
        else:
            t_det = det[0]
            if t_det < t_onset:  # detected before onset
                early += 1

            else:  # detected after onset
                delays.append(t_det - t_onset)

    delays = np.asarray(delays, dtype=float)
    miss_rate = np.nan if n_anom == 0 else misses / n_anom
    early_rate = np.nan if n_anom == 0 else early / n_anom

    return delays, miss_rate, early_rate


def detection_timing_metrics_dynamic(
    y_true,
    y_scores,
    thresholds,  # list[np.ndarray] (one per episode) or np.ndarray (single episode)
    warmup: int = 10,
    freeze_on_onset: bool = True,
):
    """
    Same logic/shape as detection_timing_metrics_static, but with time-varying thresholds.

    thresholds:
      - list of 1D arrays: thresholds[e][t]
      - or a single 1D array (used for all episodes only if you pass one episode)
    """
    # normalize thresholds to a per-episode list
    if isinstance(thresholds, list):
        th_list = thresholds
    else:
        th = np.asarray(thresholds).ravel()
        th_list = [th] * len(y_scores)

    delays = []
    misses = 0
    early = 0
    n_anom = 0

    for i, (yt, ys) in enumerate(zip(y_true, y_scores)):
        yt = np.asarray(yt)
        ys = np.asarray(ys)
        ths = np.asarray(th_list[i]).ravel()

        if len(ths) != len(ys):
            raise ValueError(f"Length mismatch in episode {i}: len(thresholds)={len(ths)} vs len(scores)={len(ys)}")

        onset = np.where(yt == 1)[0]
        if len(onset) == 0:
            delays.append(np.nan)
            continue

        n_anom += 1
        t_onset = int(onset[0])

        if freeze_on_onset:
            ths = ths.copy()
            ths[t_onset:] = ths[t_onset - 1] if t_onset > 0 else ths[0]

        # warmup: disallow detections before warmup
        det = np.where((np.arange(len(ys)) >= warmup) & (ys > ths))[0]

        if len(det) == 0:
            misses += 1
        else:
            t_det = int(det[0])
            if t_det < t_onset:
                early += 1
            else:
                delays.append(t_det - t_onset)

    delays = np.asarray(delays, dtype=float)
    miss_rate = np.nan if n_anom == 0 else misses / n_anom
    early_rate = np.nan if n_anom == 0 else early / n_anom
    return delays, miss_rate, early_rate


def compute_fixed_metrics(y_true, y_pred):
    """
    Compute metrics based binary detections
    """
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()
    conf_matrix = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = conf_matrix.ravel()
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    f1 = f1_score(y_true, y_pred)
    metrics = {"TP": tp, "TN": tn, "FP": fp, "FN": fn, "TPR": tpr, "FPR": fpr, "F1": f1}
    return metrics
