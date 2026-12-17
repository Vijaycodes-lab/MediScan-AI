"""Standalone pure-PyTorch MobileNetV2 binary classifier and domain-gate loader.

Matches torchvision.models.mobilenet_v2 state_dict keys and forward math exactly
so production inference does not need to import torchvision, pandas, or sklearn.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


class ConvBNReLU6(nn.Sequential):
    def __init__(
        self,
        in_planes: int,
        out_planes: int,
        kernel_size: int = 3,
        stride: int = 1,
        groups: int = 1,
    ) -> None:
        padding = (kernel_size - 1) // 2
        super().__init__(
            nn.Conv2d(
                in_planes,
                out_planes,
                kernel_size,
                stride,
                padding,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_planes),
            nn.ReLU6(inplace=True),
        )


class InvertedResidual(nn.Module):
    def __init__(
        self, inp: int, oup: int, stride: int, expand_ratio: int
    ) -> None:
        super().__init__()
        self.use_res_connect = stride == 1 and inp == oup
        hidden_dim = int(round(inp * expand_ratio))

        layers: list[nn.Module] = []
        if expand_ratio != 1:
            layers.append(ConvBNReLU6(inp, hidden_dim, kernel_size=1))
        layers.extend(
            [
                ConvBNReLU6(hidden_dim, hidden_dim, stride=stride, groups=hidden_dim),
                nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
                nn.BatchNorm2d(oup),
            ]
        )
        self.conv = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_res_connect:
            return x + self.conv(x)
        return self.conv(x)


def build_mobilenetv2_features() -> nn.Sequential:
    """Build the MobileNetV2 convolutional backbone matching torchvision keys."""
    input_channel = 32
    last_channel = 1280
    inverted_residual_setting = [
        [1, 16, 1, 1],
        [6, 24, 2, 2],
        [6, 32, 3, 2],
        [6, 64, 4, 2],
        [6, 96, 3, 1],
        [6, 160, 3, 2],
        [6, 320, 1, 1],
    ]

    features: list[nn.Module] = [ConvBNReLU6(3, input_channel, stride=2)]
    for t, c, n, s in inverted_residual_setting:
        for i in range(n):
            stride = s if i == 0 else 1
            features.append(
                InvertedResidual(input_channel, c, stride, expand_ratio=t)
            )
            input_channel = c
    features.append(ConvBNReLU6(input_channel, last_channel, kernel_size=1))
    return nn.Sequential(*features)


class MobileNetV2Binary(nn.Module):
    """Exact MobileNetV2 architecture with single-logit binary classification head."""

    def __init__(self, dropout: float = 0.3) -> None:
        super().__init__()
        self.features = build_mobilenetv2_features()
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(1280, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        return self.classifier(x)


def load_inference_checkpoint(
    checkpoint_path: Path,
    device: str | torch.device = "cpu",
) -> tuple[nn.Module, dict[str, Any]]:
    """Load MobileNetV2 binary weights on CPU and discard duplicate state_dict."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint.pop("model_state_dict")
    model = MobileNetV2Binary()
    model.load_state_dict(state_dict)
    del state_dict
    model.to(device)
    model.eval()
    return model, checkpoint


def load_domain_gate_checkpoint(
    gate_path: Path,
    device: str | torch.device = "cpu",
) -> tuple[nn.Sequential, torch.Tensor, dict[str, Any]]:
    """Load compact fp16-stored ImageNet MobileNetV2 features, centroids, and PCA subspace."""
    if not gate_path.exists():
        raise FileNotFoundError(f"Domain gate checkpoint not found: {gate_path}")

    payload = torch.load(gate_path, map_location=device, weights_only=False)
    fp16_sd = payload.pop("features_state_dict")
    features = build_mobilenetv2_features()
    fp32_sd = {k: v.float() for k, v in fp16_sd.items()}
    del fp16_sd
    features.load_state_dict(fp32_sd)
    del fp32_sd
    features.to(device)
    features.eval()

    centroids = payload.pop("centroids").float().to(device)
    if "pca_mean" in payload:
        payload["pca_mean"] = payload["pca_mean"].float().to(device)
    if "pca_components" in payload:
        payload["pca_components"] = payload["pca_components"].float().to(device)
    return features, centroids, payload


def load_scope_classifier_checkpoint(
    scope_path: Path,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load optional supervised linear scope classifier head (<50 KB)."""
    if not scope_path.exists():
        raise FileNotFoundError(f"Scope classifier not found: {scope_path}")
    payload = torch.load(scope_path, map_location=device, weights_only=False)
    payload["coef"] = payload["coef"].float().to(device)
    payload["intercept"] = payload["intercept"].float().to(device)
    return payload
