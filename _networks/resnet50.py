from typing import Any, Dict

import timm
from torch import Tensor

from _networks import register_network
from _networks._utils import BaseNetwork

_AVAILABLE_TIMM_MODELS = set(timm.list_models(pretrained=True))


def _resolve_model_name(requested: str) -> str:
    normalized = requested.strip()
    if normalized in _AVAILABLE_TIMM_MODELS:
        return normalized

    aliases: Dict[str, str] = {
        "resnet-50": "resnet50",
        "microsoft/resnet-50": "resnet50",
        "hf_hub:microsoft/resnet-50": "resnet50",
        "pytorch/resnet-50": "resnet50",
    }
    fallback = aliases.get(normalized.lower(), "resnet50")
    if fallback not in _AVAILABLE_TIMM_MODELS:
        fallback = "resnet50"

    if fallback != normalized:
        print(
            f"[ResNet50] Requested model '{requested}' unavailable; "
            f"falling back to '{fallback}'."
        )
    return fallback

@register_network("resnet50")
class ResNet50(BaseNetwork):
    """ResNet-50 backbone wrapper built on top of timm."""

    def __init__(
        self,
        model_name: str = "resnet50",
        num_classes: int = 100,
        pretrained: bool = True,
        drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        global_pool: str = "avg",
        **kwargs: Any,
    ) -> None:
        super().__init__()
        model_name = _resolve_model_name(model_name)

        print(
            f"Using ResNet backbone: {model_name}\tpretrained: {pretrained}\t"
            f"num_classes: {num_classes}"
        )

        self.model = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=num_classes,
            drop_rate=drop_rate,
            drop_path_rate=drop_path_rate,
            global_pool=global_pool,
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
