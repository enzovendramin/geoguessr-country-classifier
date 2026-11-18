"""Model definitions."""

import torch
from torch import nn

# Options of the "model" section of a CNN config, with their defaults (the stage 4 baseline).
SMALL_CNN_DEFAULTS = {"name": "small_cnn", "channels": [32, 64, 128, 256], "dropout": 0.3, "batchnorm": True}


def conv_block(in_channels: int, out_channels: int, batchnorm: bool = True) -> nn.Sequential:
    """Two 3x3 convolutions (each followed by BatchNorm if enabled, then ReLU), then halve the resolution.

    Without BatchNorm the convolutions get their own bias term (BatchNorm already provides one).
    """
    layers = []
    for c_in in (in_channels, out_channels):
        layers.append(nn.Conv2d(c_in, out_channels, kernel_size=3, padding=1, bias=not batchnorm))
        if batchnorm:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
    layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


class SmallCNN(nn.Module):
    """Baseline CNN trained from scratch.

    With the default 4 blocks:
    224x224x3 -> 112x112x32 -> 56x56x64 -> 28x28x128 -> 14x14x256
              -> global average pooling (256 numbers) -> dropout -> linear (one score per class)
    Each extra block halves the resolution again (5 blocks -> 7x7 maps).
    """

    def __init__(self, num_classes: int, channels=(32, 64, 128, 256), dropout: float = 0.3, batchnorm: bool = True):
        super().__init__()
        blocks, in_ch = [], 3
        for out_ch in channels:
            blocks.append(conv_block(in_ch, out_ch, batchnorm))
            in_ch = out_ch
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(in_ch, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(x)))


def model_options(model_cfg) -> dict:
    """Full model options from a config's "model" section.

    Accepts the old form (just the name, e.g. "small_cnn", in runs before 2026-11-18) and the
    new form (a dict). Missing options take the baseline defaults; unknown options are an error,
    so a saved config always describes the model that was actually built.
    """
    if isinstance(model_cfg, str):
        model_cfg = {"name": model_cfg}
    if model_cfg.get("name") != "small_cnn":
        raise ValueError(f"unknown model: {model_cfg.get('name')}")
    unknown = set(model_cfg) - set(SMALL_CNN_DEFAULTS)
    if unknown:
        raise ValueError(f"unknown model options: {sorted(unknown)}")
    return {**SMALL_CNN_DEFAULTS, **model_cfg}


def build_model(model_cfg, num_classes: int) -> nn.Module:
    opts = model_options(model_cfg)
    return SmallCNN(num_classes, channels=opts["channels"], dropout=opts["dropout"], batchnorm=opts["batchnorm"])
