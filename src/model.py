"""Multi-Task EfficientNet-B2 architecture & uncertainty-weighted MTL loss."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
from torchvision.models import EfficientNet_B2_Weights, efficientnet_b2

from src.taxonomy import HEAD_SPECS


class AutoPartMultiTaskNet(nn.Module):
    """EfficientNet-B2 shared backbone with 5 specialized attribute heads.

    Architecture inspired by the single-head VW EfficientNet-B2 classifier
    (1408-dim pooled representation + Dropout(0.3) + Linear heads).
    """

    def __init__(
        self,
        pretrained: bool = True,
        dropout_p: float = 0.3,
        active_heads: Optional[Iterable[str]] = None,
    ) -> None:
        super().__init__()
        weights = EfficientNet_B2_Weights.IMAGENET1K_V1 if pretrained else None
        base = efficientnet_b2(weights=weights)

        self.features = base.features
        self.avgpool = base.avgpool
        self.feature_dim: int = base.classifier[1].in_features  # 1408 for B2

        head_names = list(active_heads) if active_heads is not None else list(HEAD_SPECS.keys())
        self.head_names: List[str] = head_names

        self.heads = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Dropout(p=dropout_p),
                    nn.Linear(self.feature_dim, len(HEAD_SPECS[name])),
                )
                for name in head_names
            }
        )

    def freeze_backbone(self) -> None:
        """Stage 1: Freeze convolutional feature extractor; train heads only."""
        for param in self.features.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self) -> None:
        """Stage 2: Unfreeze all parameters for full end-to-end fine-tuning."""
        for param in self.features.parameters():
            param.requires_grad = True

    def count_parameters(self) -> Tuple[int, int]:
        """Return (trainable_params, total_params)."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return trainable, total

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        feat_map = self.features(x)
        pooled = self.avgpool(feat_map)
        return torch.flatten(pooled, 1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        emb = self.forward_features(x)
        return {name: head(emb) for name, head in self.heads.items()}


class AutoPartONNXWrapper(nn.Module):
    """Tuple-output wrapper for clean ONNX export (fixed head order)."""

    def __init__(self, mtl_model: AutoPartMultiTaskNet) -> None:
        super().__init__()
        self.mtl_model = mtl_model
        self.head_names = list(mtl_model.head_names)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        feat_map = self.mtl_model.features(x)
        pooled = torch.flatten(self.mtl_model.avgpool(feat_map), 1)
        logits = tuple(self.mtl_model.heads[name](pooled) for name in self.head_names)
        return logits + (feat_map,)


class UncertaintyWeightedMTLLoss(nn.Module):
    """Homoscedastic uncertainty-weighted multi-task cross-entropy loss.

    Reference: Kendall, Gal & Cipolla (CVPR 2018)
    L = sum_t (0.5 * exp(-s_t) * L_t + 0.5 * s_t), where s_t = log(sigma_t^2).
    """

    def __init__(
        self,
        head_names: Optional[List[str]] = None,
        label_smoothing: float = 0.05,
    ) -> None:
        super().__init__()
        self.head_names = head_names or list(HEAD_SPECS.keys())
        self.ce_loss = nn.CrossEntropyLoss(label_smoothing=label_smoothing, ignore_index=-100)
        self.log_vars = nn.ParameterDict(
            {name: nn.Parameter(torch.zeros(1)) for name in self.head_names}
        )

    def forward(
        self,
        logits_dict: Dict[str, torch.Tensor],
        targets_dict: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        total_loss = torch.zeros(1, device=next(iter(logits_dict.values())).device)
        task_losses: Dict[str, float] = {}

        for name in self.head_names:
            if name not in logits_dict or name not in targets_dict:
                continue
            target = targets_dict[name]
            if (target != -100).sum() == 0:
                continue
            ce = self.ce_loss(logits_dict[name], target)
            log_var = torch.clamp(self.log_vars[name], min=-4.0, max=4.0)
            precision = torch.exp(-log_var)
            weighted = 0.5 * precision * ce + 0.5 * log_var
            total_loss = total_loss + weighted
            task_losses[name] = float(ce.detach().item())

        return total_loss.squeeze(), task_losses


def compute_energy_ood_score(
    logits: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Compute energy score E(x) = -T * logsumexp(logits / T).

    Lower (more negative) energy indicates high in-distribution confidence;
    higher (closer to 0 or positive) energy indicates out-of-distribution input.
    """
    return -temperature * torch.logsumexp(logits / temperature, dim=-1)
