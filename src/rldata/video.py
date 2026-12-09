# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------
from typing import Literal

import cv2
import imageio
import numpy as np
import torch
import torchvision


def save_video_cv2(frames: np.ndarray, save_path: str, fps: int = 30, codec: str = "mp4v"):
    assert frames.ndim == 4, "Frames should be a 4D array (N, H, W, C)"
    T, H, W, C = frames.shape
    fourcc = cv2.VideoWriter_fourcc(*codec)
    video = cv2.VideoWriter(save_path, fourcc, fps, (W, H))
    for frame in frames:
        video.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    video.release()


def load_video_cv2(save_path: str) -> np.ndarray:
    video = cv2.VideoCapture(save_path)
    frames = []
    while True:
        ret, frame = video.read()
        if not ret:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    video.release()
    return np.asarray(frames, dtype=np.uint8)


def save_video_iio(frames: np.ndarray, save_path: str, fps: int = 30, codec: Literal["png", "libx264"] = "libx264"):
    assert frames.ndim == 4, "Frames should be a 4D array (N, H, W, C)"
    writer = imageio.get_writer(save_path, fps=fps, codec=codec)
    for frame in frames:
        writer.append_data(frame)
    writer.close()


def load_video_iio(save_path: str) -> np.ndarray:
    frames = imageio.mimread(save_path)
    return np.array(frames)


def save_video_torch(frames: np.ndarray, save_path: str, fps: int = 30, codec: str = "libx264"):
    assert frames.ndim == 4, "Frames should be a 4D array (N, H, W, C)"
    video_tensor = torch.from_numpy(frames)  # .permute(0, 3, 1, 2)  # NCHW
    torchvision.io.write_video(save_path, video_tensor, fps=fps, video_codec=codec)


def load_video_torch(save_path: str) -> np.ndarray:
    video_tensor, _, _ = torchvision.io.read_video(save_path)
    frames = video_tensor.numpy()  # NHWC
    return frames
