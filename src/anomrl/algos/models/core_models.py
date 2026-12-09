# ----------------------------------------------------------------------------------------------------------------------
# Copyright©[2026] Fraunhofer-Gesellschaft zur Foerderung der angewandten Forschung e.V. acting on behalf of its
# Fraunhofer-Institut für Kognitive Systeme IKS. All rights reserved.
# This software is subject to the terms and conditions of the GNU GPLv2 (https://www.gnu.de/documents/gpl-2.0.de.html).
#
# Contact: karsten.roscher@iks.fraunhofer.de
# ----------------------------------------------------------------------------------------------------------------------
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

NET_ARCHS = {
    "tiny": (64, 64),
    "small": (256, 256),
    "medium": (512, 256, 128),
    "large": (1024, 512, 256, 128),
    "deep": (200, 200, 200, 200),
}


def build_ffn(input_size: int, output_size: int, hidden_sizes: tuple[int, ...], activation="ReLU", p_dropout=0.0):
    assert len(hidden_sizes) >= 1, "At least one hidden layer is required"
    activation_fn = getattr(nn, activation)()
    layers = []
    prev = input_size
    for hs in hidden_sizes:
        layers.append(nn.Linear(prev, hs))
        layers.append(activation_fn)
        if p_dropout > 0.0:
            layers.append(nn.Dropout(p=p_dropout))
        prev = hs
    layers.append(nn.Linear(prev, output_size))
    return nn.Sequential(*layers)


class Mlp(nn.Module):
    def __init__(self, input_size: int, output_size: int, net_arch: str = "medium", **kwargs):
        super().__init__(**kwargs)
        hidden_sizes = NET_ARCHS[net_arch]
        self.layers = build_ffn(input_size, output_size, hidden_sizes=hidden_sizes, **kwargs)

    def forward(self, x):
        out = self.layers(x)
        return out


class Lstm(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=256, num_layers=1, fc_dim=128, **kwargs):
        super().__init__(**kwargs)
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.fc = nn.Sequential(nn.Linear(hidden_dim, fc_dim), nn.ReLU(), nn.Linear(fc_dim, output_dim))

    def forward(self, x):
        batch_size, _, _ = x.shape
        h_0 = torch.zeros(self.num_layers, batch_size, self.hidden_dim).to(x.device)
        c_0 = torch.zeros(self.num_layers, batch_size, self.hidden_dim).to(x.device)
        lstm_out, (hn, cn) = self.lstm(x, (h_0, c_0))
        out = self.fc(lstm_out)
        return out


def conv_out(h_in, padding, kernel_size, stride):
    return int((h_in + 2.0 * padding - (kernel_size - 1.0) - 1.0) / stride + 1.0)


def conv_out_shape(h_in, padding, kernel_size, stride):
    return tuple(conv_out(x, padding, kernel_size, stride) for x in h_in)


class CnnEncoder(nn.Module):
    def __init__(
        self,
        img_shape: tuple[int, int, int],
        embed_size: int = 128,
        depth: int = 32,
        kernel_size=4,
        stride=2,
        activation="ReLU",
    ):
        super().__init__()
        assert img_shape[0] == 3 or img_shape[0] == 1, "Only RGB or grayscale images supported; Channel must be first"
        self.img_shape = img_shape
        activation_fn = getattr(nn, activation)()

        conv = nn.Sequential(
            nn.Conv2d(self.img_shape[0], depth * 1, kernel_size, stride),
            activation_fn,
            nn.Conv2d(depth * 1, depth * 2, kernel_size, stride),
            activation_fn,
            nn.Conv2d(depth * 2, depth * 4, kernel_size, stride),
            activation_fn,
            nn.Conv2d(depth * 4, depth * 8, kernel_size, stride),
            activation_fn,
        )
        with torch.no_grad():
            x = torch.zeros(1, *img_shape)
            conv_size = conv(x).size()[1:]

        linear = nn.Linear(np.prod(conv_size).item(), embed_size)
        self.layers = nn.Sequential(conv, nn.Flatten(), linear)

    def forward(self, x):
        assert x.ndim == 4  # (B, C, H, W)
        assert x.shape[1:] == self.img_shape
        out = self.layers(x)
        return out


class CnnDecoder(nn.Module):
    def __init__(
        self,
        img_shape: tuple[int, int, int],
        embed_size: int,
        depth: int = 32,
        kernel_size: int = 5,
        stride=2,
        activation: str = "ReLU",
    ):
        super().__init__()
        activation_fn = getattr(nn, activation)()
        self.img_shape = img_shape
        self.embed_size = embed_size
        conv1_shape = conv_out_shape(img_shape[1:], 0, kernel_size + 1, stride)
        conv2_shape = conv_out_shape(conv1_shape, 0, kernel_size + 1, stride)
        conv3_shape = conv_out_shape(conv2_shape, 0, kernel_size, stride)
        upconv_size = conv_out_shape(conv3_shape, 0, kernel_size, stride)
        self.layers = nn.Sequential(
            nn.Linear(embed_size, depth * 32 * upconv_size[0] * upconv_size[1]),
            nn.Unflatten(1, (depth * 32, *upconv_size)),
            nn.ConvTranspose2d(depth * 32, depth * 4, kernel_size, stride, output_padding=0),
            activation_fn,
            nn.ConvTranspose2d(depth * 4, depth * 2, kernel_size, stride, output_padding=0),
            activation_fn,
            nn.ConvTranspose2d(depth * 2, depth * 1, kernel_size + 1, stride, output_padding=0),
            activation_fn,
            nn.ConvTranspose2d(depth * 1, self.img_shape[0], kernel_size + 1, stride, output_padding=0),
        )

    def forward(self, x):
        assert x.ndim == 2
        assert x.shape[1] == self.embed_size
        out = self.layers(x)
        assert out.shape[1:] == self.img_shape  # (C, H, W)
        return out


class CnnAutoencoder(nn.Module):
    def __init__(
        self,
        img_shape: tuple[int, int, int],
        depth: int = 32,
        embed_size: int = 128,
        activation: str = "ReLU",
    ):
        super().__init__()
        self.embed_size = embed_size
        self.depth = depth
        self.encoder = CnnEncoder(img_shape, embed_size=embed_size, depth=depth, activation=activation)
        self.decoder = CnnDecoder(img_shape, embed_size=embed_size, depth=depth, activation=activation)

    def forward(self, x):
        """The forward function takes in an image and returns the reconstructed image."""
        z = self.encoder(x)
        out = self.decoder(z)
        return out, z
