from typing import Optional

import torch
import torch.nn as nn

from _networks import register_network
from _networks._utils import BaseNetwork

try:  # pragma: no cover
    from torchvision.models import resnet18 as tv_resnet18  # type: ignore
    from torchvision.models import ResNet18_Weights  # type: ignore[attr-defined]
except Exception:  # pragma: no cover
    tv_resnet18 = None  # type: ignore[assignment]
    ResNet18_Weights = None  # type: ignore[assignment]


def _build_backbone(pretrained: bool) -> nn.Module:
    if tv_resnet18 is None:
        raise RuntimeError("torchvision is required to use the resnet18 backbone.")

    if pretrained:
        try:  # torchvision >= 0.13
            weights = ResNet18_Weights.IMAGENET1K_V1 if ResNet18_Weights is not None else None
            return tv_resnet18(weights=weights)
        except Exception:  # torchvision < 0.13
            return tv_resnet18(pretrained=True)

    try:
        return tv_resnet18(weights=None)
    except Exception:
        return tv_resnet18(pretrained=False)


@register_network("resnet18")
class ResNet18(BaseNetwork):
    """ResNet-18 backbone with optional pretrained weights."""

    def __init__(self, num_classes: int, pretrained: bool = True, drop_rate: float = 0.0) -> None:
        super().__init__()
        backbone = _build_backbone(pretrained)

        # Extract stem and residual layers from torchvision backbone
        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool

        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.avgpool = backbone.avgpool

        in_features = backbone.fc.in_features
        self.dropout = nn.Dropout(p=drop_rate) if drop_rate > 0 else nn.Identity()
        self.classifier = nn.Linear(in_features, num_classes)
        self.embed_dim = in_features

        self._features = nn.Sequential(
            self.conv1,
            self.bn1,
            self.relu,
            self.maxpool,
            self.layer1,
            self.layer2,
            self.layer3,
            self.layer4,
        )

        # Replace classifier while retaining pretrained trunk weights
        if backbone.fc.out_features != num_classes:
            with torch.no_grad():
                nn.init.normal_(self.classifier.weight, mean=0.0, std=0.01)
                nn.init.zeros_(self.classifier.bias)

    def forward(self, x: torch.Tensor, returnt: str = "out"):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        feature = torch.flatten(x, 1)

        if returnt == "features":
            return feature

        logits = self.classifier(self.dropout(feature))

        if returnt == "out":
            return logits
        if returnt == "all":
            return logits, feature

        raise NotImplementedError(f"Unknown return type: {returnt}")
