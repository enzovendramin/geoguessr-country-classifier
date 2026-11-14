"""Model definitions."""

import torch
from torch import nn


def conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """Two 3x3 convolutions (each followed by BatchNorm + ReLU), then halve the resolution."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    """Baseline CNN trained from scratch.

    224x224x3 -> 112x112x32 -> 56x56x64 -> 28x28x128 -> 14x14x256
              -> global average pooling (256 numbers) -> dropout -> linear (one score per class)
    """

    def __init__(self, num_classes: int, channels=(32, 64, 128, 256), dropout: float = 0.3):
        super().__init__()
        blocks, in_ch = [], 3
        for out_ch in channels:
            blocks.append(conv_block(in_ch, out_ch))
            in_ch = out_ch
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(in_ch, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(x)))


def build_model(name: str, num_classes: int) -> nn.Module:
    if name == "small_cnn":
        return SmallCNN(num_classes)
    raise ValueError(f"unknown model: {name}")
