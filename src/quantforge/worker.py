"""Single evaluation in a separate process with no access to API credentials via its environment."""

import contextlib
import json
import sys
from pathlib import Path


def run(request):
    import torch

    from hires.data import CALIBRATION
    from hires.quantize import model_load, tokens
    from quantforge.search.scoring import evaluate, fit

    from .programs.executor import install
    from .protocol import require

    torch.manual_seed(0)
    torch.set_num_threads(request.get("threads", 4))
    spec = request["model"]
    name = spec["path"]
    device = request["device"]
    ids = tokens(Path(spec["cache"]) / CALIBRATION)
    limit = request.get("smoke_limit")
    require(
        (len(ids) >= 8 and len(ids) % 4 == 0 and ids.size(1) >= 8)
        if limit
        else ids.shape == (128, 2048),
        "Invalid calibration dimensions",
    )
    model = model_load(name)
    task = request["kind"]
    if request["suite"] != "wt2" and task not in ("C", "P"):
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=True)
    else:
        tokenizer = None

    def score():
        return evaluate(model, tokenizer, spec["cache"], spec.get("tasks"), request["suite"], limit)

    if task == "bf16":
        model.to(device)
        return score()
    with torch.inference_mode():
        result = {}
        try:
            result["payload"] = install(
                model,
                ids,
                request["source"],
                device,
                teacher=lambda: model_load(name),
                site=request.get("site"),
                kind=task,
                prefix=request.get("prefix"),
                arm=request.get("arm", "joint"),
                global_measure=request.get("global_measure", False),
                report=result,
                snapshot=request.get("snapshot"),
            )
        except torch.cuda.OutOfMemoryError:
            raise
        except (
            ArithmeticError,
            AttributeError,
            IndexError,
            TypeError,
            KeyError,
            ValueError,
            RuntimeError,
            AssertionError,
        ) as exc:
            return {"entry_failure": type(exc).__name__, "reason": str(exc)[:400]}
    if task not in ("C", "P"):
        result["values"] = score()
        result["score"] = (
            result["values"]["wikitext2"]
            if request["suite"] == "wt2"
            else fit(result["values"], request["bf16"])
        )
    return result


if __name__ == "__main__":
    with contextlib.redirect_stdout(sys.stderr):
        response = run(json.load(sys.stdin))
    print(json.dumps(response, allow_nan=False))
