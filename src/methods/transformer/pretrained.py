"""Text-pretrained backbones with trainable positions and layer norms."""

import torch
from torch import nn
from transformers import GPT2Config, GPT2Model, RobertaConfig, RobertaModel

from methods.transformer.model import PatchTransformer


class _PretrainedPatchTransformer(PatchTransformer):
    def __init__(
        self, backbone: GPT2Model | RobertaModel, positions: nn.Embedding,
        pretrained_model_id: str,
    ) -> None:
        super().__init__(backbone.config.hidden_size)
        self.backbone = backbone.requires_grad_(False)
        self.pretrained_model_id = pretrained_model_id
        positions.requires_grad_(True)
        for module in self.backbone.modules():
            if isinstance(module, nn.LayerNorm):
                module.requires_grad_(True)

    def encode(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.backbone(inputs_embeds=tokens, return_dict=True).last_hidden_state


class GPT2PatchTransformer(_PretrainedPatchTransformer):
    """Encode patches with the first six causal GPT-2 small layers."""

    def __init__(self, pretrained_model_id: str) -> None:
        config = GPT2Config(
            vocab_size=50257, n_embd=768, n_head=12, n_layer=6, n_positions=1024,
            use_cache=False,
        )
        backbone = GPT2Model(config)
        super().__init__(backbone, backbone.wpe, pretrained_model_id)

    def load_pretrained(self) -> None:
        """Initialize the backbone at the start of training."""
        pretrained = GPT2Model.from_pretrained(
            self.pretrained_model_id, config=self.backbone.config, token=False,
        )
        self.backbone.load_state_dict(pretrained.state_dict())


class RobertaPatchTransformer(_PretrainedPatchTransformer):
    """Encode patches with the first six bidirectional RoBERTa-base layers."""

    def __init__(self, pretrained_model_id: str) -> None:
        config = RobertaConfig(
            vocab_size=50265, hidden_size=768, num_attention_heads=12,
            num_hidden_layers=6, intermediate_size=3072, max_position_embeddings=514,
            type_vocab_size=1, layer_norm_eps=1e-5, use_cache=False,
        )
        backbone = RobertaModel(config, add_pooling_layer=False)
        super().__init__(
            backbone, backbone.embeddings.position_embeddings, pretrained_model_id,
        )

    def load_pretrained(self) -> None:
        """Initialize the backbone at the start of training."""
        pretrained = RobertaModel.from_pretrained(
            self.pretrained_model_id, config=self.backbone.config, token=False,
            add_pooling_layer=False,
        )
        self.backbone.load_state_dict(pretrained.state_dict())
