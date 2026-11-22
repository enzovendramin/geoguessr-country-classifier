"""StreetCLIP image tower + classification head, with only the last transformer blocks trainable (stage 8).

Partial fine-tuning: the first blocks of the vision transformer stay frozen (their pretrained
weights never change) and run without keeping anything for backpropagation, which saves most of
the GPU memory; the last `unfreeze_blocks` blocks, the final layer norm, the projection to the
768-number embedding and the classification head are trained.

The weights are kept in FP32 (32-bit floats): the optimizer's small updates would be lost in FP16.
Speed comes from mixed precision (autocast) in the training script instead.

The head can start from the trained linear classifier of stage 5/6 (StandardScaler + logistic
regression): standardisation followed by a linear layer is itself a linear layer, so both fold
into one `nn.Linear`. Training then starts from the linear-probe accuracy instead of a random head,
which avoids large, noisy gradients flowing into the pretrained blocks at the start ("LP-FT":
linear probing, then fine-tuning; Kumar et al., 2022).

Auxiliary heads (stage 10b, multi-task): optional extra linear outputs on the same embedding, one per
auxiliary target. They start at zero, so at first they send no gradient into the pretrained blocks (the
gradient reaching the embedding is the head's weights times the error) and only shape the features as
their weights grow. Without them the model and its checkpoints are exactly the earlier ones.
"""

import os

os.environ.setdefault("USE_TF", "0")

import numpy as np
import torch
from torch import nn

from geoguessr_classifier.encoders import STREETCLIP_ID


def load_streetclip_vision():
    """StreetCLIP image tower with its projection, in FP32 (the text tower is not loaded)."""
    from transformers import CLIPVisionModelWithProjection
    # from_pretrained loads FP32 weights by default; use_safetensors=False: see encoders.load_streetclip.
    # "sdpa" attention does not store the 577 x 577 attention matrices for backpropagation.
    return CLIPVisionModelWithProjection.from_pretrained(
        STREETCLIP_ID, use_safetensors=False, attn_implementation="sdpa")


def _run_block(layer, hidden):
    out = layer(hidden, None, None)
    return out[0] if isinstance(out, tuple) else out  # the return type depends on the transformers version


class StreetCLIPClassifier(nn.Module):
    def __init__(self, vision_with_projection, n_classes: int, unfreeze_blocks: int, aux_classes=()):
        super().__init__()
        self.vision = vision_with_projection.vision_model
        self.projection = vision_with_projection.visual_projection
        n_blocks = len(self.layers)
        if not 0 <= unfreeze_blocks <= n_blocks:
            raise ValueError(f"unfreeze_blocks must be between 0 and {n_blocks}")
        self.split = n_blocks - unfreeze_blocks
        self.head = nn.Linear(self.projection.out_features, n_classes)
        self.aux_heads = nn.ModuleList(nn.Linear(self.projection.out_features, n) for n in aux_classes)
        for head in self.aux_heads:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

        for p in self.vision.parameters():
            p.requires_grad = False
        for p in self.projection.parameters():
            p.requires_grad = False
        if unfreeze_blocks > 0:
            for layer in self.layers[self.split:]:
                for p in layer.parameters():
                    p.requires_grad = True
            for module in (self.vision.post_layernorm, self.projection):
                for p in module.parameters():
                    p.requires_grad = True

    @property
    def layers(self):
        """The 24 transformer blocks (a property, so they are not registered twice in the state dict)."""
        return self.vision.encoder.layers

    def frozen_part(self, images):
        """Patch embeddings + frozen blocks, computed without a backpropagation graph."""
        with torch.no_grad():
            hidden = self.vision.pre_layrnorm(self.vision.embeddings(images))
            for layer in self.layers[:self.split]:
                hidden = _run_block(layer, hidden)
        return hidden

    def embed(self, images):
        """The 768-number StreetCLIP embedding (as get_image_features), through the trainable blocks."""
        hidden = self.frozen_part(images)
        for layer in self.layers[self.split:]:
            hidden = _run_block(layer, hidden)
        return self.projection(self.vision.post_layernorm(hidden[:, 0]))

    def forward(self, images, with_aux: bool = False):
        embedding = self.embed(images)
        if not with_aux:
            return self.head(embedding)
        return self.head(embedding), [head(embedding) for head in self.aux_heads]

    def init_head_from_probe(self, probe_pipeline) -> None:
        """Fold StandardScaler + LogisticRegression into the head: W' = W / s, b' = b - W' m."""
        scaler, classifier = probe_pipeline[0], probe_pipeline[-1]
        mean, scale = np.asarray(scaler.mean_), np.asarray(scaler.scale_)
        weight = np.asarray(classifier.coef_) / scale[None, :]
        bias = np.asarray(classifier.intercept_) - weight @ mean
        with torch.no_grad():
            self.head.weight.copy_(torch.as_tensor(weight, dtype=torch.float32))
            self.head.bias.copy_(torch.as_tensor(bias, dtype=torch.float32))

    def trainable_state(self) -> dict:
        """Only the trained parameters (the frozen ones are the public StreetCLIP weights): ~200 MB
        for 4 blocks instead of 1.2 GB for the whole tower."""
        return {name: p.detach().cpu() for name, p in self.named_parameters() if p.requires_grad}

    def load_trainable_state(self, state: dict) -> None:
        missing, unexpected = self.load_state_dict(state, strict=False)
        trainable = {name for name, p in self.named_parameters() if p.requires_grad}
        if unexpected or (trainable - set(state)):
            raise ValueError(f"checkpoint does not match the model: unexpected {unexpected[:3]}, "
                             f"missing trainable {sorted(trainable - set(state))[:3]}")


def build_streetclip_classifier(n_classes: int, unfreeze_blocks: int, aux_classes=()) -> StreetCLIPClassifier:
    return StreetCLIPClassifier(load_streetclip_vision(), n_classes, unfreeze_blocks, aux_classes)
