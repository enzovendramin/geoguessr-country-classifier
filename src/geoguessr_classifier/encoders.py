"""Pretrained image encoders used frozen (stage 5): each turns an image into an embedding.

An *embedding* is a vector of numbers summarising the image (1280 numbers for EfficientNet-B0,
768 for StreetCLIP). The encoders are never trained here: images go through them once, the
embeddings are saved, and only a small linear classifier is trained on top.

Each encoder comes with its own standard preprocessing (resize, centered square crop,
normalisation), as expected by its pretrained weights.
"""

import os
from dataclasses import dataclass

# transformers would otherwise also import TensorFlow (installed globally on this machine),
# which is not used and costs memory.
os.environ.setdefault("USE_TF", "0")

import torch
from torch import nn
from torchvision.transforms import v2

STREETCLIP_ID = "geolocal/StreetCLIP"
# The original CLIP ViT-L/14 at 336 px: StreetCLIP's starting point before its geolocation pretraining.
CLIP_L14_ID = "openai/clip-vit-large-patch14-336"
CLIP_MODELS = {"streetclip": STREETCLIP_ID, "clip_l14": CLIP_L14_ID}
CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


@dataclass
class Encoder:
    name: str
    model: nn.Module
    transform: v2.Compose
    resize: int          # shorter side after resizing (pixels)
    crop: int            # side of the centered square the model sees
    dim: int             # embedding size

    @torch.no_grad()
    def embed(self, images: torch.Tensor) -> torch.Tensor:
        return self.model(images).float()


def _transform(resize: int, crop: int, mean, std) -> v2.Compose:
    return v2.Compose([
        v2.Resize(resize, interpolation=v2.InterpolationMode.BICUBIC),
        v2.CenterCrop(crop),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean, std),
    ])


class _EfficientNetFeatures(nn.Module):
    """EfficientNet-B0 without its ImageNet classification layer: image -> 1280 numbers."""

    def __init__(self):
        super().__init__()
        from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0
        net = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        self.features, self.pool = net.features, net.avgpool

    def forward(self, x):
        return self.pool(self.features(x)).flatten(1)


class _StreetCLIPImage(nn.Module):
    """StreetCLIP image tower: image -> 768 numbers in the shared image/text space."""

    def __init__(self, clip_model):
        super().__init__()
        self.clip = clip_model

    def forward(self, x):
        return self.clip.get_image_features(pixel_values=x)


class StreetCLIPWithProbe(nn.Module):
    """StreetCLIP image tower + the trained linear probe, as one differentiable model.

    Reproduces the scikit-learn pipeline (StandardScaler + LogisticRegression) in PyTorch, so
    gradients can flow from a country score back to the image (needed for heatmaps).
    """

    def __init__(self, clip_model, probe_pipeline):
        super().__init__()
        scaler, classifier = probe_pipeline[0], probe_pipeline[-1]
        device = next(clip_model.parameters()).device
        self.clip = clip_model
        self.register_buffer("mean", torch.tensor(scaler.mean_, dtype=torch.float32, device=device))
        self.register_buffer("scale", torch.tensor(scaler.scale_, dtype=torch.float32, device=device))
        self.register_buffer("weight", torch.tensor(classifier.coef_, dtype=torch.float32, device=device))
        self.register_buffer("bias", torch.tensor(classifier.intercept_, dtype=torch.float32, device=device))

    def classify(self, features):
        return ((features.float() - self.mean) / self.scale) @ self.weight.T + self.bias

    def forward(self, x):
        return self.classify(self.clip.get_image_features(pixel_values=x))

    def tokens(self, x):
        """Token representations entering the last transformer block (B x 577 x 1024)."""
        out = self.clip.vision_model(pixel_values=x, output_hidden_states=True)
        return out.hidden_states[-2]

    def head(self, tokens):
        """Last transformer block + image projection + linear probe."""
        vision = self.clip.vision_model
        hidden = vision.encoder.layers[-1](tokens, None, None)
        hidden = hidden[0] if isinstance(hidden, tuple) else hidden  # depends on transformers version
        pooled = vision.post_layernorm(hidden[:, 0])
        return self.classify(self.clip.visual_projection(pooled))


def load_streetclip(device, model_id: str = STREETCLIP_ID):
    """Full StreetCLIP model (image + text towers) and its tokenizer, in half precision on GPU.
    model_id=CLIP_L14_ID loads the original CLIP ViT-L/14 (336 px) instead, same architecture."""
    from transformers import CLIPModel, CLIPTokenizer
    # use_safetensors=False: load the official weights file of the repo (pytorch_model.bin, read
    # safely with weights_only). Otherwise transformers downloads another 1.7 GB from an unmerged
    # automatic-conversion pull request on the Hub.
    model = CLIPModel.from_pretrained(model_id, use_safetensors=False)
    model = (model.half() if device.type == "cuda" else model).to(device).eval()
    return model, CLIPTokenizer.from_pretrained(model_id)


PREPROCESSING = {  # name -> (resize, crop, mean, std, embedding size)
    "efficientnet_b0": (256, 224, IMAGENET_MEAN, IMAGENET_STD, 1280),
    "streetclip": (336, 336, CLIP_MEAN, CLIP_STD, 768),
    "clip_l14": (336, 336, CLIP_MEAN, CLIP_STD, 768),
}


def preprocessing(name: str):
    """(transform, resize, crop) expected by an encoder's pretrained weights."""
    resize, crop, mean, std, _ = PREPROCESSING[name]
    return _transform(resize, crop, mean, std), resize, crop


def build_encoder(name: str, device) -> Encoder:
    if name == "efficientnet_b0":
        model = _EfficientNetFeatures().to(device).eval()
    elif name in CLIP_MODELS:
        clip, _ = load_streetclip(device, CLIP_MODELS[name])
        model = _StreetCLIPImage(clip).eval()
    else:
        raise ValueError(f"unknown encoder: {name}")
    transform, resize, crop = preprocessing(name)
    return Encoder(name, model, transform, resize, crop, PREPROCESSING[name][4])
