"""Registered patch transformer versions."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from methods.sequence import ModelSettings, SequenceVersion
from methods.unet.versions import HBO_HBR_DENSE, LONG_COSINE_TRAINING, dense_gated

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import nn


@dataclass(frozen=True)
class TransformerVersion(SequenceVersion):
    backbone: Literal["patch-encoder", "gpt2", "roberta"] = "patch-encoder"
    pretrained_model_id: str | None = None

    def model_spec(self) -> tuple[Callable[..., nn.Module], ModelSettings]:
        if self.backbone == "patch-encoder":
            from methods.transformer.model import PatchEncoder

            return PatchEncoder, {}

        from methods.transformer.pretrained import (
            GPT2PatchTransformer,
            RobertaPatchTransformer,
        )

        assert self.pretrained_model_id is not None
        factory = (
            GPT2PatchTransformer if self.backbone == "gpt2" else RobertaPatchTransformer
        )
        return factory, {"pretrained_model_id": self.pretrained_model_id}


PATCH_ENCODER = TransformerVersion(
    name="transformer_v1_patch-encoder",
    family="transformer",
    training=replace(LONG_COSINE_TRAINING, learning_rate=5e-4),
    background_datasets=HBO_HBR_DENSE.background_datasets,
    input_mode=HBO_HBR_DENSE.input_mode,
    windowed_inference=HBO_HBR_DENSE.windowed_inference,
    run_simulation=HBO_HBR_DENSE.run_simulation,
)

GPT2 = replace(
    PATCH_ENCODER, name="transformer_v3_gpt2-frozen",
    backbone="gpt2", pretrained_model_id="openai-community/gpt2",
    training=replace(LONG_COSINE_TRAINING, learning_rate=1e-4),
)

ROBERTA = replace(
    GPT2, name="transformer_v5_roberta-frozen",
    backbone="roberta", pretrained_model_id="FacebookAI/roberta-base",
)

VERSIONS = (
    PATCH_ENCODER,
    dense_gated(PATCH_ENCODER, "transformer_v2_patch-encoder-gated"),
    GPT2,
    dense_gated(GPT2, "transformer_v4_gpt2-frozen-gated"),
    ROBERTA,
    dense_gated(ROBERTA, "transformer_v6_roberta-frozen-gated"),
)
