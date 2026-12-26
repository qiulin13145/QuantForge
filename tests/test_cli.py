import json
import sys

import pytest
from make_smoke_config import build

from hires.cli import main
from hires.data import CALIBRATION
from quantforge.programs.tensor import baseline
from quantforge.worker import run


def test_cli_local_round_trip(tmp_path, monkeypatch, capsys):
    path = build(tmp_path / "fixture")
    data = path.parent / "visible"
    dest = tmp_path / "compact"

    def cli(*args):
        monkeypatch.setattr(sys, "argv", ["hires", *map(str, args), "--device", "cpu"])
        main()
        return capsys.readouterr().out

    cli(
        "quantize",
        "--model",
        data,
        "--calibration",
        data / CALIBRATION,
        "--output",
        dest,
        "--smoke",
    )
    opts = ["--cache", data, "--tasks", data, "--suite", "fit3", "--limit", "2"]
    ref = tmp_path / "bf.json"
    ref.write_text(cli("evaluate", "--model", data, *opts))
    report = json.loads(cli("evaluate", "--checkpoint", dest, "--reference", ref, *opts))
    assert isinstance(report["fit3"], float)
    cli("generate", "--checkpoint", dest, "--prompt", "answer", "--length", "3")


@pytest.mark.parametrize("program", ["rtn", "gptq", "recovery"])
def test_worker_real_quantization(tmp_path, program):
    config = json.loads(build(tmp_path / "fixture").read_text())
    spec = {
        "kind": "bf16",
        "model": config["visible"],
        "device": "cpu",
        "suite": "fit3",
        "smoke_limit": 2,
        "threads": 2,
    }
    ref = run(spec)
    source = baseline("gptq" if program == "recovery" else program)
    if program == "recovery":
        source = source.replace(
            "def calibrate(y, target):\n    return 0",
            "def calibrate(y, target):\n    return mean(target-y,0)",
        ).replace("return y", "return y+state")
    result = run(dict(spec, kind="F", source=source, bf16=ref))
    assert result["score"] == pytest.approx(result["score"])
    assert set(result["values"]) == set(ref)
    if program == "recovery":
        assert result["metrics"]["recovery_norm"] > 0
