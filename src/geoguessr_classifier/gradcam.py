"""Grad-CAM: which regions of the image pushed the model towards a given country.

Steps (Selvaraju et al., 2017):
  1. run the image and keep the feature maps of a chosen convolutional layer;
  2. backpropagate the score of the target class to get the gradient of that score with
     respect to each feature map (how much the score would change if the map got stronger);
  3. weight each map by its average gradient, sum them and keep the positive part;
  4. normalise to [0, 1]. The result is a coarse map (e.g. 14x14) to upsample over the image.
`GradCAM` is for convolutional networks (baseline CNN, EfficientNet). `ViTGradCAM` adapts the
same idea to Vision Transformers (StreetCLIP): the image is split into a grid of patches, each
becoming a token; the token representations of one layer play the role of the feature maps.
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
        return _normalise(cam), logits.detach()


def _normalise(cam: torch.Tensor) -> torch.Tensor:
    cam_max = cam.flatten(1).max(dim=1).values.clamp(min=1e-8)
    return cam / cam_max[:, None, None]


class ViTGradCAM:
    """Grad-CAM for a Vision Transformer, computed on the tokens entering its last block.

    The model must provide two methods:
      tokens(images) -> (B, 1 + h*w, channels): token representations before the last block
                         (token 0 = class token, the image summary; then the patches in grid order);
      head(tokens)   -> (B, n_classes): last block + projection + classifier.
    The last block's *output* cannot be used: there only the class token feeds the result, so
    the patches would get zero gradient. Splitting the forward pass also saves memory: the first
    blocks run without keeping anything for backpropagation.

    Large ViTs also produce a few "outlier" patch tokens (about 3 per image in StreetCLIP), with
    norms 10-20x the median, usually in low-information areas such as the sky: the model uses
    them as internal scratch space (Darcet et al., 2023, "Vision Transformers Need Registers").
    They would dominate the map, so tokens whose norm exceeds `outlier_ratio` x the median are
    set to zero before normalising.

    Token-level Grad-CAM is noisy (each patch gets an independent value), so the map is smoothed
    with a small Gaussian blur (`smooth_sigma`, in patches) to show regions rather than speckles.
    """

    def __init__(self, model: nn.Module, grid: int, outlier_ratio: float = 3.0, smooth_sigma: float = 1.0):
        self.model = model
        self.grid = grid
        self.outlier_ratio = outlier_ratio
        radius = max(1, round(2 * smooth_sigma))
        x = torch.arange(-radius, radius + 1, dtype=torch.float32)
        kernel_1d = torch.exp(-x ** 2 / (2 * smooth_sigma ** 2))
        kernel = torch.outer(kernel_1d, kernel_1d)
        self.kernel = (kernel / kernel.sum())[None, None]             # 1 x 1 x k x k

    def __call__(self, images: torch.Tensor, target_classes: torch.Tensor | None = None):
        self.model.eval()
        with torch.no_grad():
            tokens = self.model.tokens(images)
        tokens = tokens.detach().requires_grad_(True)
        with torch.enable_grad():
            logits = self.model.head(tokens)
            if target_classes is None:
                target_classes = logits.argmax(dim=1)
            (grads,) = torch.autograd.grad(logits.gather(1, target_classes[:, None]).sum(), tokens)
        patches, grads = tokens[:, 1:].detach().float(), grads[:, 1:].float()  # drop the class token
        weights = grads.mean(dim=1, keepdim=True)                     # importance of each channel
        cam = F.relu((weights * patches).sum(dim=2))                  # B x (h*w)
        norms = patches.norm(dim=2)
        outliers = norms > self.outlier_ratio * norms.median(dim=1, keepdim=True).values
        cam = cam.masked_fill(outliers, 0.0).reshape(-1, 1, self.grid, self.grid)
        kernel = self.kernel.to(cam.device)
        cam = F.conv2d(cam, kernel, padding=kernel.shape[-1] // 2)[:, 0]
        return _normalise(cam), logits.detach().float()
