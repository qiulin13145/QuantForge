# QuantForge and HiRes

This repository contains two Python packages for Block-32 MXFP4 W4A4 quantization with BF16 KV cache.

- [QuantForge](docs/search.md) runs a new API-driven search from [bare GPTQ](src/quantforge/programs/gptq.py). The [proposer and coder instructions](src/quantforge/agents/prompts.py), interpreter, controller, scoring and audit logic are included.
- [HiRes](docs/hires.md) builds portable quantized checkpoints and runs inference. It includes the reference implementation, lossless metadata compression, grouped Triton kernels and CUDA Graph decoding.

Use Python 3.11 or 3.12 on Linux or macOS. Install the PyTorch build appropriate for your hardware first. The optimized backend requires CUDA and Triton. The reference path also runs on CPU.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install '.[data]'
```

## Quantize a local model

Use a local Hugging Face checkpoint and an integer calibration tensor of shape `[128, 2048]`. The [input guide](docs/data.md) covers optional preparation from local shards.

```bash
hires quantize --model models/Qwen3-4B \
  --calibration data/Qwen3-4B/calib_c4_n128_l2048_s0.pt \
  --output checkpoints/hires
hires generate --checkpoint checkpoints/hires --prompt "Explain quantization." --length 64
```

Add `--optimized` for fused CUDA inference. Add `--device cpu` to both commands for the CPU reference path. HiRes requires no API key.

## Start a search

Copy [the configuration](configs/production.json), set local paths for both models and their [inputs](docs/data.md), and set `OPENAI_API_KEY`, `QUANTFORGE_PROPOSER_MODEL` and `QUANTFORGE_CODER_MODEL` in your environment. Set `QUANTFORGE_API_BASE` for a compatible endpoint. Check the provider's seed, JSON mode and reasoning-effort support before using the template. Search invokes the configured services and can incur charges.

```bash
quantforge search --config configs/production.json --run runs/discovery --steps 1
quantforge audit --run runs/discovery
quantforge evaluate --config configs/production.json --program runs/discovery/best.py
```

Run the search command again without `--steps` to continue. Keep the workspace private. This release supplies executable methods for new runs. It contains no historical search trajectory or experiment outputs.

[MIT license](LICENSE). Model and dataset terms apply separately.
