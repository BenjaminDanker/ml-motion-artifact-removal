from collections.abc import Callable, Iterator
from dataclasses import replace

import pytest
import torch
from transformers import GPT2Config, GPT2Model, RobertaConfig, RobertaModel

from evaluation.sequence import LoadedSequenceDenoiser
from methods.base import Version
from methods.registry import REGISTRY
from methods.sequence import SequenceVersion
from methods.transformer import pretrained


@pytest.fixture(autouse=True)
def single_thread() -> Iterator[None]:
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


def _unexpected_pretrained(*args: object, **kwargs: object) -> None:
    pytest.fail("Constructing or restoring a model must not load pretrained weights.")


@pytest.mark.parametrize(
    "name",
    ["unet_v18", "mcunet_v2", "transformer_v1", "transformer_v3", "transformer_v5"],
)
def test_attention_models_predict_shape_preserving_artifacts(
    name: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    for backbone in (GPT2Model, RobertaModel):
        monkeypatch.setattr(backbone, "from_pretrained", _unexpected_pretrained)
    factory, settings = REGISTRY.lookup(name).model_spec()
    model = factory(**settings).eval()
    with torch.no_grad():
        for shape in ((3, 2, 512), (2, 300), (2, 1)):
            inputs = torch.randn(shape)
            artifact = model(inputs, return_artifact=True)
            assert artifact.shape == inputs.shape
            torch.testing.assert_close(model(inputs), inputs - artifact)


@pytest.mark.parametrize(("source", "gated", "hub_id"), [
    ("transformer_v3", "transformer_v4", "openai-community/gpt2"),
    ("transformer_v5", "transformer_v6", "FacebookAI/roberta-base"),
])
def test_pretrained_patch_model_initialization_and_checkpoint_reload(
    source: str, gated: str, hub_id: str,
    version_at: Callable[[str], Version], monkeypatch: pytest.MonkeyPatch,
) -> None:
    original, twin = version_at(source), version_at(gated)
    assert isinstance(original, SequenceVersion)
    assert isinstance(twin, SequenceVersion)
    assert twin == replace(
        original, name=twin.name, training=None, checkpoint_source=original.name,
        output_low_pass_hz=0.5, motion_gate=1.0,
    )
    if source == "transformer_v3":
        config = GPT2Config(
            vocab_size=19, n_embd=16, n_layer=2, n_head=4, n_positions=32,
            use_cache=False,
        )
        backbone = GPT2Model(config)
        positions = "wpe.weight"
        norms = (".ln_1.", ".ln_2.", "ln_f.")
        loader_settings = {}
    else:
        config = RobertaConfig(
            vocab_size=19, hidden_size=16, num_hidden_layers=2, num_attention_heads=4,
            intermediate_size=32, max_position_embeddings=32, type_vocab_size=1,
            use_cache=False,
        )
        backbone = RobertaModel(config, add_pooling_layer=False)
        positions = "embeddings.position_embeddings.weight"
        norms = (".LayerNorm.",)
        loader_settings = {"add_pooling_layer": False}
    monkeypatch.setattr(pretrained, type(config).__name__, lambda **kwargs: config)
    monkeypatch.setattr(type(backbone), "from_pretrained", _unexpected_pretrained)
    factory, settings = original.model_spec()
    assert settings == {"pretrained_model_id": hub_id}
    model = factory(**settings)
    for name, parameter in model.backbone.named_parameters():
        trainable = name == positions or any(norm in name for norm in norms)
        assert parameter.requires_grad == trainable
    for module in (model.patch_embedding, model.head):
        assert all(parameter.requires_grad for parameter in module.parameters())
    patch_state = model.patch_embedding.weight.detach().clone()

    def fake_pretrained(model_id: str, **kwargs: object) -> torch.nn.Module:
        assert model_id == hub_id
        assert kwargs == {"config": config, "token": False, **loader_settings}
        return backbone

    monkeypatch.setattr(type(backbone), "from_pretrained", fake_pretrained)
    model.load_pretrained()
    pretrained_state = backbone.state_dict()
    for name, parameter in model.backbone.state_dict().items():
        torch.testing.assert_close(parameter, pretrained_state[name], rtol=0, atol=0)
    torch.testing.assert_close(model.patch_embedding.weight, patch_state)

    inputs = torch.randn(2, 2, 128)
    optimizer = torch.optim.AdamW(p for p in model.parameters() if p.requires_grad)
    model(inputs).square().mean().backward()
    optimizer.step()

    state = model.state_dict()
    original.results_dir.mkdir(parents=True)
    torch.save({
        "model_state": state, "model_settings": settings, "input_mode": "hbo-hbr",
        "scale": 1.0, "crop_length": 128, "sampling_rate_hz": 8,
    }, original.checkpoint_file)
    monkeypatch.setattr(type(backbone), "from_pretrained", _unexpected_pretrained)
    loaded = twin.load(replace(twin.evaluation, device="cpu"))
    assert isinstance(loaded, LoadedSequenceDenoiser)
    assert loaded.window_length == 128
    assert loaded.output_low_pass_hz == twin.output_low_pass_hz
    assert loaded.motion_gate == twin.motion_gate
    with torch.no_grad():
        expected = model.eval()(inputs)
        torch.testing.assert_close(loaded.model(inputs), expected, rtol=0, atol=0)
