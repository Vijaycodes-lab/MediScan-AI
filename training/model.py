"""MobileNetV2 transfer-learning binary classifier definition and loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import MobileNet_V2_Weights


def build_mobilenetv2_binary(
    pretrained: bool = True,
    freeze_until_block: int = 10,
    dropout: float = 0.3,
) -> nn.Module:
    """Create a lightweight MobileNetV2 model with a single-logit binary head."""
    weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.mobilenet_v2(weights=weights)

    if freeze_until_block > 0:
        for idx, layer in enumerate(model.features):
            if idx < freeze_until_block:
                for param in layer.parameters():
                    param.requires_grad = False

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, 1),
    )
    return model


def load_trained_checkpoint(
    checkpoint_path: Path,
    device: str | torch.device = "cpu",
) -> tuple[nn.Module, dict[str, Any]]:
    """Load saved MobileNetV2 binary checkpoint for evaluation or inference."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint.pop("model_state_dict")
    model = build_mobilenetv2_binary(pretrained=False, freeze_until_block=0)
    model.load_state_dict(state_dict)
    del state_dict
    model.to(device)
    model.eval()
    return model, checkpoint
