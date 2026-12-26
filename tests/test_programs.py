import pytest
import torch

from hires import mx, one_code
from hires.evaluate import fit
from quantforge.programs.executor import diagnostics, project
from quantforge.programs.tensor import Program, baseline, changed, parse
from quantforge.protocol import ContractError


def test_lattice_and_ties():
    b = torch.tensor([[*mx.MAGNITUDES, *mx.MIDPOINTS, -6.0] * 2, [0.0] * 32])
    e = mx.strict_exponents(b)
    assert e.tolist() == [0, -127]
    c = mx.nearest_codes(b, e)
    assert c[0].tolist() == (list(range(8)) + list(range(1, 8)) + [15]) * 2
    assert mx.decode_codes(c, e)[1].count_nonzero() == 0


def test_strict_one_code():
    torch.manual_seed(71)
    w = torch.randn(64, 96).bfloat16()
    q = mx.encode(w)[0]
    md = one_code.build_metadata(w, q)
    x = torch.randn(12, 96).bfloat16()
    events = []
    y = one_code.select(x, mx, md, "candidate", observe=events.append)
    event = events[0]
    assert ((event["base_codes"] != event["selected_codes"]).sum(-1) <= 1).all()
    assert torch.equal(event["selected_exponent"], event["exponent"])
    assert torch.equal(y.float(), event["decoded"].reshape_as(y))

    # Direct block-local reconstruction loss cannot increase.
    def loss(z):
        v = w.float().view(64, 3, 32)
        clean = x.float().view(12, 3, 32)
        return (
            (
                torch.einsum("tbi,rbi->tbr", z, q.float().view_as(v))
                - torch.einsum("tbi,rbi->tbr", clean, v)
            )
            .square()
            .sum(-1)
        )

    assert (loss(event["decoded"]) <= loss(event["q0"]) + 1e-3).all()


@pytest.mark.parametrize("name", ["rtn", "gptq"])
def test_executable_seeds(name):
    x = torch.randn(128, 64)
    w = torch.randn(96, 64)
    program = Program(baseline(name))
    result = diagnostics(program, w, x)
    assert 0 < result["mse"] < 1
    assert all(program.calls.values())


@pytest.mark.parametrize(
    "bad",
    [
        "import os",
        "x.__class__",
        "open(x)",
        "(lambda: 1)()",
        "2 ** 300",
        "__import__(x)",
        "x.to(w)",
        "x[1:]",
    ],
)
def test_reject_untrusted_source(bad):
    with pytest.raises(ContractError):
        parse(baseline("gptq").replace("return 0", "return " + bad))


def test_changed_code_must_be_live():
    with pytest.raises(ContractError):
        parse(baseline("gptq").replace("return 0", "unused = 42\n    return 0"))
    assert changed(baseline("gptq"), baseline("rtn")) == {"reconstruct"}


def test_nonlattice_rejected():
    prog = Program(baseline("gptq").replace("nearest(x)", "x"))
    with pytest.raises(ContractError):
        diagnostics(prog, torch.randn(64, 64), torch.randn(64, 64))


def test_transform_is_actually_used():
    source = baseline("rtn").replace("return 0", "return block_gram(w,w) + eye(block_gram(w,w))", 1)
    x, w = torch.randn(128, 64), torch.randn(64, 64)
    _, _, (v, z, *_) = project(Program(source), w, x)
    assert not torch.equal(z, x)
    torch.testing.assert_close(z @ v.T, x @ w.T, atol=0.35, rtol=0.06)


def test_fit_keeps_negative_damage():
    reference = {"wikitext2": 10, "c4": 20, "arc_challenge": 0.5}
    assert fit({"wikitext2": 11, "c4": 18, "arc_challenge": 0.4}, reference) == pytest.approx(
        0.5 * (0.2 / 3 + 0.2)
    )


def test_arbitrary_calibration_and_permutation():
    from quantforge.programs.tensor import FUNCTIONS, primitives

    assert set(primitives()) == set(FUNCTIONS)
    source = baseline("gptq").replace("return 0", "return (argsort(-indices(w)),0)", 1)
    source = source.replace("return 0", "return block_gram(q,q)", 1)
    source = source.replace("return 0", "return mean(target-y,0)", 1).replace(
        "return y", "return y+state"
    )
    program = Program(source)
    w = torch.randn(64, 64)
    x = torch.randn(128, 64)
    _, _, (v, z, *_) = project(program, w, x)
    torch.testing.assert_close(z @ v.T, x @ w.T, atol=1e-4, rtol=1e-4)
    assert diagnostics(program, w, x)["recovery_norm"] > 0
    assert all(program.calls.values())


def test_bad_factor_shape_rejected_before_kernel():
    bad = baseline("gptq").replace("inverse_factor(h)", "diag(h)")
    with pytest.raises(ContractError, match="factor shape"):
        diagnostics(Program(bad), torch.randn(64, 64), torch.randn(64, 64))
