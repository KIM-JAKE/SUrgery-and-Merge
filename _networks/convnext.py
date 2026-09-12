from typing import Any

import timm
from torch import Tensor

from _networks import register_network
from _networks._utils import BaseNetwork


@register_network("convnext")
class ConvNeXt(BaseNetwork):
    """ConvNeXt backbone wrapper built on top of timm."""

    def __init__(
        self,
        model_name: str = "convnext_base.fb_in22k_ft_in1k",
        num_classes: int = 100,
        pretrained: bool = True,
        drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        print(
            f"Using ConvNeXt backbone: {model_name}\tpretrained: {pretrained}\t"
            f"num_classes: {num_classes}"
        )

        self.model = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=num_classes,
            drop_rate=drop_rate,
            drop_path_rate=drop_path_rate,
            **kwargs,
        )
        self.embed_dim = getattr(self.model, "num_features", 0)

    def forward(self, x: Tensor, penultimate: bool = False, prelogits: bool = False):
        """Forward pass with optional feature inspection."""

        features = self.model.forward_features(x)
        if prelogits:
            return features

        logits = self.model.forward_head(features, pre_logits=False)

        if penultimate:
            pooled = self.model.forward_head(features, pre_logits=True)
            return pooled, logits

        return logits
