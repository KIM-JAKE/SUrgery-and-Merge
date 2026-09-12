from typing import Any, Dict

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForSequenceClassification
from transformers.tokenization_utils_base import BatchEncoding

from _networks import register_network
from _networks._utils import BaseNetwork


@register_network("bert")
class BertClassifier(BaseNetwork):
    """BERT classifier with optional IA^3 scaling."""

    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        num_classes: int = 20,
        pretrained: bool = True,
        enable_ia3: bool = False,
        ia3_init: float = 1.0,
        freeze_non_ia3: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        print(
            f"Using BERT backbone: {model_name}	pretrained: {pretrained}	"
            f"num_classes: {num_classes}	IA3={enable_ia3}"
        )

        if pretrained:
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_name,
                num_labels=num_classes,
                **kwargs,
            )
        else:
            config = AutoConfig.from_pretrained(model_name, num_labels=num_classes, **kwargs)
            self.model = AutoModelForSequenceClassification.from_config(config)

        self.embed_dim = getattr(self.model.config, "hidden_size", 0)
        self._ia3_enabled = bool(enable_ia3)
        self._ia3_modules = []

        if self._ia3_enabled:
            self._apply_ia3(init_value=ia3_init)
            if freeze_non_ia3:
                for name, param in self.model.named_parameters():
                    if not name.endswith("ia3_scaling"):
                        param.requires_grad = False

    def forward(self, inputs, penultimate: bool = False, prelogits: bool = False):
        """Forward pass supporting optional feature extraction."""

        device = next(self.parameters()).device
        inputs = self._ensure_device(inputs, device)

        need_hidden = penultimate or prelogits
        outputs = self.model(
            **inputs,
            output_hidden_states=need_hidden,
            return_dict=True,
        )
        logits = outputs.logits

        if not need_hidden:
            return logits

        hidden = outputs.hidden_states[-1][:, 0, :]
        if prelogits and not penultimate:
            return hidden
        if penultimate:
            return hidden, logits
        return logits

    @staticmethod
    def _ensure_device(inputs, device: torch.device):
        if isinstance(inputs, BatchEncoding):
            return inputs.to(device)
        if isinstance(inputs, dict):
            moved: Dict[str, torch.Tensor] = {}
            for key, value in inputs.items():
                moved[key] = value.to(device) if hasattr(value, "to") else value
            return moved
        raise TypeError(f"Unsupported input type for BERT network: {type(inputs)!r}")

    def _apply_ia3(self, init_value: float) -> None:
        backbone = getattr(self.model, "bert", None)
        if backbone is None or not hasattr(backbone, "encoder"):
            raise ValueError("IA^3 injection currently supports BERT-like models with a .bert.encoder")

        encoder = backbone.encoder
        if not hasattr(encoder, "layer"):
            raise ValueError("BERT encoder does not expose layers; cannot apply IA^3")

        target_paths = (
            "attention.self.key",
            "attention.self.value",
            "attention.output.dense",
            "intermediate.dense",
        )

        for layer_idx, layer_module in enumerate(encoder.layer):
            for path in target_paths:
                module = self._resolve_module(layer_module, path)
                if not isinstance(module, nn.Linear):
                    raise TypeError(
                        f"IA^3 target {path} in layer {layer_idx} is not nn.Linear (got {type(module)!r})"
                    )
                self._attach_ia3_scaling(module, init_value)
                self._ia3_modules.append(module)

    @staticmethod
    def _resolve_module(root: nn.Module, path: str) -> nn.Module:
        module: nn.Module = root
        for attr in path.split("."):
            module = getattr(module, attr)
        return module

    @staticmethod
    def _attach_ia3_scaling(module: nn.Linear, init_value: float) -> None:
        if hasattr(module, "ia3_scaling"):
            return

        scale = nn.Parameter(torch.full((module.out_features,), float(init_value)))
        module.register_parameter("ia3_scaling", scale)
        original_forward = module.forward

        def ia3_forward(self_module: nn.Linear, input, *args, **kwargs):  # type: ignore[override]
            output = original_forward(input, *args, **kwargs)
            view_shape = [1] * output.dim()
            view_shape[-1] = -1
            scaling = self_module.ia3_scaling.view(*view_shape)
            return output * scaling

        module.forward = ia3_forward.__get__(module, module.__class__)
