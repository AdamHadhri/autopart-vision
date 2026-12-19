"""Stage 3: Pure-PyTorch Grad-CAM++ explainability on EfficientNet-B2 features[-1]."""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.model import AutoPartMultiTaskNet


class GradCAMPlusPlus:
    """Grad-CAM++ for multi-task EfficientNet-B2 models.

    Computes second-order / third-order gradient-weighted activation maps
    from `model.features[-1]` for any chosen prediction head.
    """

    def __init__(self, model: AutoPartMultiTaskNet) -> None:
        self.model = model
        self.target_layer = model.features[-1]
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None
        self._handles = []
        self._register_hooks()

    def _register_hooks(self) -> None:
        def forward_hook(_module, _inp, output):
            self._activations = output

        def backward_hook(_module, _grad_in, grad_out):
            self._gradients = grad_out[0]

        self._handles.append(self.target_layer.register_forward_hook(forward_hook))
        self._handles.append(self.target_layer.register_full_backward_hook(backward_hook))

    def remove_hooks(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def generate(
        self,
        input_tensor: torch.Tensor,
        head_name: str = "model_family",
        class_idx: Optional[int] = None,
    ) -> Tuple[np.ndarray, int, float]:
        """Return (heatmap_01 [H, W], target_class_idx, target_prob)."""
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        logits_dict = self.model(input_tensor)
        logits = logits_dict[head_name]
        probs = F.softmax(logits, dim=1)

        if class_idx is None:
            class_idx = int(torch.argmax(logits, dim=1).item())

        score = logits[0, class_idx]
        score.backward(retain_graph=False)

        if self._activations is None or self._gradients is None:
            raise RuntimeError("Grad-CAM++ hooks did not capture activations/gradients.")

        acts = self._activations.detach()[0]  # [C, h, w]
        grads = self._gradients.detach()[0]   # [C, h, w]

        grads_sq = grads.pow(2)
        grads_cu = grads.pow(3)
        sum_acts = torch.sum(acts * grads_cu, dim=(1, 2), keepdim=True)
        eps = 1e-8
        alpha_denom = 2.0 * grads_sq + sum_acts
        alpha_denom = torch.where(alpha_denom != 0.0, alpha_denom, torch.ones_like(alpha_denom) * eps)
        alphas = grads_sq / alpha_denom

        weights = torch.sum(alphas * F.relu(grads), dim=(1, 2))  # [C]
        cam = torch.sum(weights.view(-1, 1, 1) * acts, dim=0)
        cam = F.relu(cam)

        cam_np = cam.cpu().numpy()
        if cam_np.max() > 0:
            cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min() + 1e-8)

        _, _, H, W = input_tensor.shape
        cam_resized = cv2.resize(cam_np, (W, H), interpolation=cv2.INTER_CUBIC)
        cam_resized = np.clip(cam_resized, 0.0, 1.0)
        return cam_resized, class_idx, float(probs[0, class_idx].item())


def overlay_heatmap(
    pil_image: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.45,
) -> Image.Image:
    """Overlay a [0, 1] Grad-CAM++ heatmap onto an RGB PIL image."""
    rgb = np.array(pil_image.convert("RGB").resize((heatmap.shape[1], heatmap.shape[0])))
    heatmap_uint8 = np.uint8(255 * heatmap)
    colored_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
    blended = np.uint8((1.0 - alpha) * rgb + alpha * colored_rgb)
    return Image.fromarray(blended)
