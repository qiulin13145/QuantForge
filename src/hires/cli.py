"""Command-line entry points for construction, loading, evaluation and replay."""

import argparse
import json
from pathlib import Path

from .checkpoint import load_checkpoint
from .data import prepare
from .evaluate import evaluate, fit
from .quantize import ABLATIONS, model_load, quantize, tokens


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="action", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--model", required=True)
    prep.add_argument("--data", required=True, help="Two C4 shards and WikiText-2 test.parquet")
    prep.add_argument("--output", required=True)
    build = commands.add_parser("quantize")
    build.add_argument("--model", required=True)
    build.add_argument("--calibration", required=True)
    build.add_argument("--output", required=True)
    build.add_argument("--stage", type=int, choices=[1, 2, 3], default=3)
    build.add_argument("--ablation", choices=ABLATIONS)
    build.add_argument(
        "--smoke", action="store_true", help="Explicitly allow a reduced calibration fixture"
    )
    eval_cmd = commands.add_parser("evaluate")
    eval_cmd.add_argument("--suite", default="fit7", choices=["wt2", "fit3", "fit7"])
    eval_cmd.add_argument("--cache", required=True)
    eval_cmd.add_argument("--tasks")
    eval_cmd.add_argument(
        "--reference", help="JSON produced by evaluate --model on the same inputs"
    )
    eval_cmd.add_argument("--limit", type=int, help="Reduced smoke evaluation only")
    gen = commands.add_parser("generate")
    gen.add_argument("--prompt", required=True)
    gen.add_argument(
        "--graph", action="store_true", help="Fixed length greedy replay without EOS stopping"
    )
    bench = commands.add_parser("benchmark")
    bench.add_argument("--tokens", required=True, help="Token cache with one or more prompt rows")
    bench.add_argument("--repeats", type=int, default=3)
    for action in (gen, bench):
        action.add_argument("--length", type=int, default=128)
    for action in (eval_cmd, gen, bench):
        group = action.add_mutually_exclusive_group(required=True)
        group.add_argument("--checkpoint")
        group.add_argument("--model", help="BF16 baseline")
        action.add_argument("--optimized", action="store_true")
        action.add_argument(
            "--stage", type=int, choices=[1, 2, 3], help="Replay stage II from a full checkpoint"
        )
    for action in (build, eval_cmd, gen, bench):
        action.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    if args.action == "prepare":
        return prepare(args.model, args.data, args.output)
    if args.action == "quantize":
        quantize(
            args.model,
            tokens(args.calibration),
            args.output,
            device=args.device,
            stage=args.stage,
            smoke=args.smoke,
            ablation=args.ablation,
        )
        return
    if args.model and (args.optimized or args.stage):
        parser.error("Stage and optimization flags require a checkpoint")
    if getattr(args, "graph", False) or args.action == "benchmark":
        if args.device != "cuda" or (args.checkpoint and not args.optimized):
            parser.error("CUDA graphs require CUDA and fused HiRes or BF16")
        if args.checkpoint:
            info = json.loads((Path(args.checkpoint) / "hires.json").read_text())
            if info["stage"] == 1 or info.get("ablation") in ("no-interleave", "nearest"):
                parser.error("This reference-only variant cannot be captured")
    if args.action == "evaluate":
        if args.suite != "wt2" and not args.tasks:
            parser.error("Supply --tasks for multiple choice tasks")
        if args.limit is not None and args.limit <= 0:
            parser.error("Expected a positive limit")
    name = args.checkpoint or args.model
    model = (
        load_checkpoint(name, args.device, args.optimized, args.stage)
        if args.checkpoint
        else model_load(name).to(args.device)
    )
    if args.action == "benchmark":
        from .graph import benchmark

        x = tokens(args.tokens)[:1].to(args.device)
        report = benchmark(model, x, args.length, args.repeats)
        if args.checkpoint:
            report["bundle_bytes"] = sum(
                p.stat().st_size for p in Path(name).iterdir() if p.is_file()
            )
        print(json.dumps(report, indent=2))
        return
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    if args.action == "evaluate":
        values = evaluate(model, tok, args.cache, args.tasks, args.suite, args.limit)
        report = {
            "values": values,
            "suite": args.suite,
            "limit": args.limit,
            "bf16": bool(args.model),
        }
        if args.reference:
            ref = json.loads(Path(args.reference).read_text())
            if not ref["bf16"] or ref["suite"] != args.suite or ref["limit"] != args.limit:
                parser.error("Incompatible reference")
            report[args.suite] = (
                fit(values, ref["values"]) if args.suite != "wt2" else values["wikitext2"]
            )
        print(json.dumps(report, indent=2))
        return
    x = tok(args.prompt, return_tensors="pt", return_token_type_ids=False).to(args.device)
    if args.graph:
        from .graph import Replay

        ids, _ = Replay(model, x.input_ids).run(args.length)
    else:
        ids = model.generate(
            **x, max_new_tokens=args.length, do_sample=False, num_beams=1, use_cache=True
        )[:, x.input_ids.size(1) :]
    print(tok.decode(ids[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()
