"""Grad-CAM: which regions of the image pushed the model towards a given country.

Steps (Selvaraju et al., 2017):
  1. run the image and keep the feature maps of a chosen convolutional layer;
  2. backpropagate the score of the target class to get the gradient of that score with
     respect to each feature map (how much the score would change if the map got stronger);
  3. weight each map by its average gradient, sum them and keep the positive part;
  4. normalise to [0, 1]. The result is a coarse map (e.g. 14x14) to upsample over the image.
Only valid for convolutional networks (baseline CNN, EfficientNet), not for Transformers.
"""

import torch
import torch.nn.functional as F
from torch import nn


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.activations = None
        self.gradients = None
        target_layer.register_forward_hook(self._keep_activations)

    def _keep_activations(self, module, inputs, output):
        self.activations = output
        output.register_hook(self._keep_gradients)

    def _keep_gradients(self, grad):
        self.gradients = grad

    def __call__(self, images: torch.Tensor, target_classes: torch.Tensor | None = None):
        """Return (heatmaps of shape B x h x w in [0, 1], logits B x n_classes).

        If target_classes is None, the heatmap explains the predicted class.
        """
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = self.model(images)
            if target_classes is None:
                target_classes = logits.argmax(dim=1)
            logits.gather(1, target_classes[:, None]).sum().backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)          # importance of each map
        cam = F.relu((weights * self.activations).sum(dim=1)).detach()  # B x h x w
        cam_max = cam.flatten(1).max(dim=1).values.clamp(min=1e-8)
        return cam / cam_max[:, None, None], logits.detach()
