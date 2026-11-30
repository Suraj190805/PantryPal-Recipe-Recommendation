"""
PantryPal — Ingredient Classification Model Architecture
=========================================================

Multi-label transfer-learning classifier supporting MobileNetV2 (baseline)
and EfficientNet-B0 backbones with:
- Sigmoid output head so a single photo can detect multiple ingredients
- Explicit "other/not_food" class appended at index ``len(classes)``
- Post-hoc temperature scaling for calibrated probability outputs
- Per-class confidence thresholds and human-readable confidence labels
"""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn as nn
from torchvision import models

import config


OTHER_CLASS_NAME: str = "other/not_food"


class IngredientClassifier(nn.Module):
    """Multi-label ingredient classifier with temperature scaling.

    Parameters
    ----------
    classes : Sequence[str] | None
        Target food classes (defaults to ``config.INGREDIENT_CLASSES``).
        An explicit ``"other/not_food"`` class is appended automatically.
    backbone : str
        ``"mobilenet_v2"`` (baseline) or ``"efficientnet_b0"``.
    pretrained : bool
        Whether to load ImageNet pretrained backbone weights.
    dropout : float
        Dropout probability before the linear classification head.
    temperature : float
        Initial temperature scaling parameter (> 0).
    thresholds : dict[str, float] | float | None
        Per-class decision thresholds (defaults to ``config.CONFIDENCE_THRESHOLD``).
    """

    def __init__(
        self,
        classes: Sequence[str] | None = None,
        backbone: str = "mobilenet_v2",
        pretrained: bool = False,
        dropout: float = 0.2,
        temperature: float = 1.0,
        thresholds: dict[str, float] | float | None = None,
    ) -> None:
        super().__init__()
        self.ingredient_classes: list[str] = list(classes or config.INGREDIENT_CLASSES)
        self.all_classes: list[str] = [*self.ingredient_classes, OTHER_CLASS_NAME]
        self.num_classes: int = len(self.all_classes)
        self.backbone_name: str = backbone

        self.features, in_features = self._build_backbone(backbone, pretrained)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(in_features, self.num_classes),
        )

        # Learnable log-temperature keeps T strictly positive after optimization
        init_temp = max(float(temperature), 1e-3)
        self.log_temperature = nn.Parameter(
            torch.tensor([init_temp], dtype=torch.float32).log()
        )

        self.thresholds: dict[str, float] = self._init_thresholds(thresholds)

    @staticmethod
    def _build_backbone(backbone: str, pretrained: bool) -> tuple[nn.Module, int]:
        if backbone == "mobilenet_v2":
            weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
            net = models.mobilenet_v2(weights=weights)
            return net.features, net.last_channel
        if backbone == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            net = models.efficientnet_b0(weights=weights)
            in_features = net.classifier[1].in_features
            return net.features, in_features
        raise ValueError(
            f"Unsupported backbone '{backbone}'. Choose 'mobilenet_v2' or 'efficientnet_b0'."
        )

    def _init_thresholds(
        self, thresholds: dict[str, float] | float | None
    ) -> dict[str, float]:
        default_t = (
            float(thresholds)
            if isinstance(thresholds, (int, float))
            else config.CONFIDENCE_THRESHOLD
        )
        mapping = {cls_name: default_t for cls_name in self.all_classes}
        if isinstance(thresholds, dict):
            for name, val in thresholds.items():
                if name in mapping:
                    mapping[name] = float(val)
        return mapping

    @property
    def temperature(self) -> torch.Tensor:
        """Current positive temperature scalar."""
        return self.log_temperature.exp().clamp(min=1e-3)

    def set_temperature(self, value: float) -> None:
        """Set calibrated temperature scalar."""
        safe = max(float(value), 1e-3)
        with torch.no_grad():
            self.log_temperature.copy_(torch.tensor([safe]).log())

    def freeze_backbone(self, freeze: bool = True) -> None:
        """Freeze or unfreeze backbone parameters for transfer learning."""
        for param in self.features.parameters():
            param.requires_grad = not freeze

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Return uncalibrated raw logits of shape ``(B, num_classes)``."""
        feats = self.features(x)
        pooled = self.pool(feats)
        return self.classifier(pooled)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return temperature-scaled logits of shape ``(B, num_classes)``."""
        logits = self.forward_logits(x)
        return logits / self.temperature

    def predict_probs(self, x: torch.Tensor) -> torch.Tensor:
        """Return calibrated multi-label probabilities via sigmoid."""
        scaled_logits = self.forward(x)
        return torch.sigmoid(scaled_logits)

    @torch.inference_mode()
    def predict(
        self,
        image: torch.Tensor,
        *,
        top_k: int | None = None,
        threshold_override: float | None = None,
        include_other: bool = False,
    ) -> list[dict[str, Any]]:
        """Run multi-label prediction on a single image tensor.

        Parameters
        ----------
        image : torch.Tensor
            Preprocessed tensor of shape ``(1, 3, H, W)`` or ``(3, H, W)``.
        top_k : int | None
            Optional cap on returned predictions.
        threshold_override : float | None
            Optional global threshold overriding per-class thresholds.
        include_other : bool
            Whether to include ``"other/not_food"`` in the returned list.
        """
        self.eval()
        if image.ndim == 3:
            image = image.unsqueeze(0)

        device = next(self.parameters()).device
        probs = self.predict_probs(image.to(device))[0].cpu().tolist()

        other_idx = len(self.all_classes) - 1
        other_prob = float(probs[other_idx])

        results: list[dict[str, Any]] = []
        for idx, cls_name in enumerate(self.ingredient_classes):
            score = float(probs[idx])
            thresh = (
                float(threshold_override)
                if threshold_override is not None
                else self.thresholds[cls_name]
            )
            if score >= thresh:
                results.append(
                    {
                        "ingredient": cls_name,
                        "confidence": round(score, 4),
                        "confidence_label": config.confidence_label(score),
                    }
                )

        if include_other and (
            not results or other_prob >= self.thresholds[OTHER_CLASS_NAME]
        ):
            results.append(
                {
                    "ingredient": OTHER_CLASS_NAME,
                    "confidence": round(other_prob, 4),
                    "confidence_label": config.confidence_label(other_prob),
                }
            )

        results.sort(key=lambda item: item["confidence"], reverse=True)
        if top_k is not None:
            results = results[:top_k]
        return results
