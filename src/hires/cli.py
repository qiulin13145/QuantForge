"""Calibration, construction and inference."""

import argparse

from .checkpoint import load_checkpoint
from .data import prepare
from .quantize import quantize, tokens


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="action", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--data", required=True, help="Local C4 and WikiText shards")
    build = commands.add_parser("quantize")
    for cmd in prep, build:
        cmd.add_argument("--model", required=True)
        cmd.add_argument("--output", required=True)
    build.add_argument("--calibration", required=True)
    build.add_argument(
        "--trial",
        choices=["paper", "frozen"],
        required=True,
        help="Stage I diagonal trials: paper uses one-code A4 for full builds, frozen reproduces nearest A4 with FP16 intermediates",
    )
    build.add_argument("--teacher-device", help="Optional teacher device such as cuda:1")
    build.add_argument(
        "--smoke", action="store_true", help="Allow reduced synthetic input dimensions"
    )
    gen = commands.add_parser("generate")
    gen.add_argument("--checkpoint", required=True)
    gen.add_argument("--prompt", required=True)
    gen.add_argument("--length", type=int, default=128)
    gen.add_argument(
        "--graph", action="store_true", help="Fixed-count greedy replay without EOS stopping"
    )
    gen.add_argument("--optimized", action="store_true")
    for cmd in build, gen:
        cmd.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    a = parser.parse_args()
    if a.action == "prepare":
        return prepare(a.model, a.data, a.output)
    if a.action == "quantize":
        quantize(
            a.model,
            tokens(a.calibration),
            a.output,
            device=a.device,
            smoke=a.smoke,
            teacher_device=a.teacher_device,
            trial=a.trial,
        )
        return
    if a.length < 1 or a.graph and (a.device != "cuda" or not a.optimized or a.length < 2):
        parser.error(
            "Use a positive length. Graph replay requires CUDA, --optimized and at least two tokens."
        )
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.checkpoint, local_files_only=True)
    model = load_checkpoint(a.checkpoint, a.device, a.optimized)
    x = tok(a.prompt, return_tensors="pt", return_token_type_ids=False).to(a.device)
    if a.graph:
        from .graph import Replay

        ids = Replay(model, x.input_ids).run(a.length)
    else:
        ids = model.generate(
            **x, max_new_tokens=a.length, do_sample=False, num_beams=1, use_cache=True
        )[:, x.input_ids.size(1) :]
    print(tok.decode(ids[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()
