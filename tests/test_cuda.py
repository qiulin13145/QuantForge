"""Target-hardware parity checks for the fused prefill, warp and terminal kernels."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")


@pytest.mark.parametrize("width", [4096, 5120])
def test_terminal(width):
    from hires.kernels import Terminal
    from hires.recovery import Accumulate

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = nn.Identity()
            self.post_attention_layernorm = nn.Identity()
            self.self_attn = nn.Module()
            self.self_attn.o_proj = nn.Identity()
            self.mlp = nn.Module()
            self.mlp.down_proj = nn.Identity()

    def model():
        return SimpleNamespace(
            device=torch.device("cuda"),
            model=SimpleNamespace(layers=[Block() for _ in range(3)], norm=nn.Identity()),
        )

    def forward(m, x, updates):
        for i, layer in enumerate(m.model.layers):
            layer.input_layernorm(x)
            x = x + layer.self_attn.o_proj(updates[2 * i])
            layer.post_attention_layernorm(x)
            x = x + layer.mlp.down_proj(updates[2 * i + 1])
        return m.model.norm(x)

    torch.manual_seed(0)
    beta = torch.randn(3, 2, device="cuda") * 0.1
    step = torch.tensor([0.5, -0.25], device="cuda")
    ref, fast = model(), model()
    Accumulate(ref, beta, step)
    fused = Terminal(fast, beta, step)
    fused.validate = False
    for shape in [(1, 1, width), (1, 64, width), (2, 1, width), (1, 1, width)]:
        x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
        updates = torch.randn((6, *shape), device="cuda", dtype=torch.bfloat16)
        assert torch.equal(forward(ref, x, updates), forward(fast, x, updates))


@pytest.mark.parametrize("d", [4096, 5120])
def test_projection_group(d):
    from hires import mx, one_code
    from hires.kernels import ProjectionGroup
    from hires.runtime import activate

    torch.manual_seed(73)
    states = []
    for _ in range(3):
        w = torch.randn(64, d, device="cuda", dtype=torch.bfloat16)
        q = mx.encode(w)[0]
        states.append(
            dict(
                transform=torch.randn(d // 32, 32, 32, device="cuda") / 6,
                serb_log2=torch.zeros(d // 32, 8, device="cuda"),
                **one_code.build_metadata(w, q),
            )
        )
    group = ProjectionGroup(states)
    for n in (64, 1, 1, 128, 13):
        x = torch.randn(1, n, d, device="cuda", dtype=torch.bfloat16)
        for i, s in enumerate(states):
            actual = group.apply(x, i)
            reference = activate(x, s, s)
            assert torch.equal(reference, actual)
