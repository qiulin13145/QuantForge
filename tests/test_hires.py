import pytest
import torch
from transformers import (
    LlamaConfig,
    LlamaForCausalLM,
    MistralConfig,
    MistralForCausalLM,
    Olmo2Config,
    Olmo2ForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
)

from hires import load_checkpoint, quantize
from hires.checkpoint import compress, expand
from hires.quantize import ABLATIONS
from hires.recovery import minimax


def test_metadata_is_bit_exact():
    values = torch.tensor([-0.0, 0.0, 1.0, -0.23456789]).expand(4, -1)
    assert torch.equal(
        expand(compress(values), values.shape).view(torch.int32), values.view(torch.int32)
    )


def test_minimax_includes_endpoints():
    h = torch.eye(2, dtype=torch.float64).expand(2, 2, 2)
    g = torch.tensor([[0.2, -0.3], [0.4, -0.6]], dtype=torch.float64)
    step, risk = minimax(h, g)
    torch.testing.assert_close(step, torch.tensor([-0.2, 0.3]))
    assert (risk < 0).all()


def fixture(root, cls=LlamaForCausalLM, config=LlamaConfig):
    torch.manual_seed(71)
    cfg = config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        tie_word_embeddings=True,
    )
    cls(cfg).bfloat16().save_pretrained(root)
    return torch.randint(0, 128, (8, 32))


@pytest.mark.parametrize(
    "cls,config",
    [
        (LlamaForCausalLM, LlamaConfig),
        (Qwen3ForCausalLM, Qwen3Config),
        (Olmo2ForCausalLM, Olmo2Config),
        (MistralForCausalLM, MistralConfig),
    ],
)
def test_standalone_roundtrip(tmp_path, cls, config):
    import shutil

    src = tmp_path / "bf"
    ids = fixture(src, cls, config)
    root = quantize(src, ids, tmp_path / "bundle", device="cpu", smoke=True, tokenizer=False)
    shutil.rmtree(src)
    model = load_checkpoint(root, "cpu")
    x = ids[:1]
    with torch.no_grad():
        y = model(x).logits
        assert torch.isfinite(y).all()
        torch.testing.assert_close(load_checkpoint(root, "cpu")(x).logits, y, rtol=0, atol=0)
        assert torch.isfinite(load_checkpoint(root, "cpu", stage=2)(x).logits).all()
    file = root / "layer-0000.safetensors"
    file.write_bytes(file.read_bytes()[:-1])
    with pytest.raises(ValueError, match="Corrupt"):
        load_checkpoint(root, "cpu")


@pytest.mark.parametrize("variant", [1, 2, *ABLATIONS])
def test_ablation(tmp_path, variant):
    ids = fixture(tmp_path / "bf")
    kwargs = {"stage": variant} if isinstance(variant, int) else {"ablation": variant}
    path = quantize(
        tmp_path / "bf",
        ids,
        tmp_path / "model",
        device="cpu",
        smoke=True,
        tokenizer=False,
        **kwargs,
    )
    with torch.no_grad():
        assert torch.isfinite(load_checkpoint(path, "cpu")(ids[:1]).logits).all()


def test_production_rejects_smoke_input(tmp_path):
    with pytest.raises(ValueError, match="128 windows"):
        quantize("unused", torch.zeros(8, 32), tmp_path / "unused")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
def test_fused_and_graph_parity(tmp_path):
    from hires.graph import benchmark

    ids = fixture(tmp_path / "bf")
    path = quantize(
        tmp_path / "bf", ids, tmp_path / "model", device="cuda", smoke=True, tokenizer=False
    )
    ref = load_checkpoint(path)
    fast = load_checkpoint(path, optimized=True)
    with torch.inference_mode():
        for n in (1, 13, 32):
            x = ids[:1, :n].cuda()
            assert torch.equal(ref(x).logits, fast(x).logits)
    assert benchmark(fast, x, 8, 1)["decode_ms_per_token"] > 0
