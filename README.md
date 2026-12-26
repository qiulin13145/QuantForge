# QuantForge and HiRes

**QuantForge** searches for quantization programs with a proposer, a coding agent and a deterministic controller. **HiRes** is a standalone post-training quantizer with geometric shaping, discrete weight and activation encoding, and structural recovery. Both use Block-32 MXFP4 W4A4 with BF16 KV cache.

| Goal | Entry point | More detail |
|---|---|---|
| Run an API-driven search | `quantforge search` | [Search protocol](docs/search.md) · [Full prompts](src/quantforge/agents/prompts.py) |
| Quantize and deploy a model | `hires quantize` | [HiRes implementation and inference](docs/hires.md) |
| Evaluate or benchmark | `hires evaluate` · `hires benchmark` | [Inputs and metrics](docs/data.md) |
| Check an installation | `python -m pytest -q` | [Tests](tests) |

This release supports **new search runs**. Results depend on the model provider, search decisions and numerical environment. The publication describes the original experiments. The repository distributes code, configuration templates and tests. Users supply model weights, datasets and credentials.

## Install

Use Linux or macOS, Python 3.11 or 3.12, and a virtual environment. For CUDA, install a compatible PyTorch build before installing this package. The accelerated path targets NVIDIA A100 with PyTorch 2.9.1+cu126, Triton 3.5.1 and Transformers 4.57.1. Small CPU tests work without Triton.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e '.[test,data]'
python -m pytest -q
```

## Try HiRes locally

This CPU example creates tiny random Llama models and synthetic input files. It exercises calibration, safe serialization, independent loading and generation without an API key. Its output has no benchmark interpretation.

```bash
python tests/make_smoke_config.py runs/tiny
hires quantize --model runs/tiny/visible \
  --calibration runs/tiny/visible/calib_c4_n128_l2048_s0.pt \
  --output runs/tiny/compact --device cpu --smoke
hires generate --checkpoint runs/tiny/compact \
  --prompt answer --length 4 --device cpu
```

## Quantize a pretrained model

Prepare the [local data](docs/data.md) once per tokenizer. The full build uses 128 C4 training windows of length 2048 with seed 0. Use a new output directory.

```bash
hires prepare --model models/Qwen3-8B --data data/raw --output data/Qwen3-8B
hires quantize --model models/Qwen3-8B \
  --calibration data/Qwen3-8B/calib_c4_n128_l2048_s0.pt \
  --output checkpoints/Qwen3-8B
hires generate --checkpoint checkpoints/Qwen3-8B --optimized \
  --prompt 'Write a Python function that reverses a list.' --length 64
```

The exported directory contains the packed projections, tokenizer, model configuration, remaining BF16 parameters and lossless auxiliary data. Inference needs no external teacher or API. On A100 the reference and optimized paths decode the strict operands for BF16 linear operations. Timing measures this software implementation. See [inference and ablations](docs/hires.md).

## Run QuantForge

Use an API supporting Chat Completions with JSON-object responses. Supply `OPENAI_API_KEY` through the environment. Set `QUANTFORGE_PROPOSER_MODEL` and `QUANTFORGE_CODER_MODEL` to model identifiers served by your provider. Optionally set `QUANTFORGE_API_BASE` to its HTTPS API root including the version path. API requests can incur charges.

To test the full controller with the synthetic fixture above and your own model provider, run one round.

```bash
quantforge search --config runs/tiny/config.json --run runs/tiny-search --steps 1
quantforge audit --run runs/tiny-search
```

For model-scale search, prepare both token caches and ARC-Challenge. Edit the paths in [the configuration](configs/production.json) if needed. Run from the repository root.

```bash
quantforge search --config configs/production.json --run runs/discovery --steps 1
quantforge audit --run runs/discovery
quantforge evaluate --config configs/production.json \
  --program runs/discovery/best.py --suite fit3
```

Repeat the search command without `--steps` to continue within the configured budgets. The exported program uses the [tensor interpreter](src/quantforge/programs/tensor.py). The search controller sends candidate code and visible metrics to the API. Hidden transfer measurements stay in the evaluator. Keep run directories private.

[MIT license](LICENSE) · Model and data licenses apply separately.
