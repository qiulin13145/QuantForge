<h1 align="center">QuantForge</h1>

<p align="center">
  <strong>Intervention-Driven Algorithm Discovery for MXFP4 Post-Training Quantization</strong>
</p>

<p align="center">
  Qiulin Shang &nbsp;·&nbsp; Zhoutong Wu &nbsp;·&nbsp; Jie Hu &nbsp;·&nbsp; Kun Yuan<br>
  <sub>Peking University</sub>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2609.34680"><img src="https://img.shields.io/badge/arXiv-2609.34680-B31B1B?logo=arxiv&amp;logoColor=white" alt="arXiv 2609.34680"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&amp;logoColor=white" alt="Python 3.11 or 3.12"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/PyTorch-%E2%89%A52.5%2C%20%3C3-DF4B2C?logo=pytorch&amp;logoColor=white" alt="PyTorch 2.5 or newer in the 2.x series"></a>
  <a href="docs/hires.md"><img src="https://img.shields.io/badge/MXFP4-W4A4KV16-007C80" alt="MXFP4 W4A4KV16"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-22834B" alt="MIT license"></a>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2609.34680"><strong>Paper</strong></a> &nbsp;·&nbsp;
  <a href="#video">Video</a> &nbsp;·&nbsp;
  <a href="#how-it-works">How it works</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#run-a-search">Run a search</a> &nbsp;·&nbsp;
  <a href="#quantize-with-hires">Use HiRes</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

<div align="center">
<a name="video"></a>

https://github.com/user-attachments/assets/5b11ed90-7b32-4e14-9cea-4be350586a56

</div>

<p align="center">
  <em>QuantForge in 60 seconds</em> &nbsp;·&nbsp; English &nbsp;·&nbsp; 1080p
</p>

## How it works

**QuantForge** searches for quantization algorithms by testing competing explanations for errors. **[HiRes](docs/hires.md)** is the resulting algorithm. You can use it directly to quantize a model.

**Why would you round 1.2 to 1.5?** In the video, a weight and an activation both start at 1.2. Their product is 1.44. With an MXFP4 scale of 1, the weight rounds down to 1.0. Now compare two ways to encode the activation.

| Activation choice | Weight × activation | Output | Absolute error |
|:--|:--:|--:|--:|
| Nearest value | 1.0 × 1.0 | 1.00 | 0.44 |
| One code changed | 1.0 × 1.5 | 1.50 | **0.06** |

The larger activation offsets part of the weight error. HiRes applies this idea to a whole block. It keeps the shared exponent fixed and changes at most one of 32 activation codes when the change reduces the block's output error.

**How can a search discover rules like this?** This release supports new searches from [bare GPTQ](src/quantforge/programs/gptq.py) using controlled experiments. Its [editable operations](docs/search.md#editable-surface) are independent of the standalone quantizer.

1. **Predict.** The [proposer](src/quantforge/agents/prompts.py) records competing explanations and predicts what each would produce before the code runs.
2. **Test.** The [controller](src/quantforge/search/controls.py) finds the lowest-cost subset of proposed controls that distinguishes the explanations. It can reuse matching measurements.
3. **Revise.** Even when a candidate loses, the finding can become a [check the next edit must pass](src/quantforge/search/contracts.py). In production, a candidate must improve on its parent on both the search and transfer models to advance.

## Quick start

Use Python 3.11 or 3.12 on Linux or macOS. Inside the virtual environment, install the [PyTorch build for your hardware](https://pytorch.org/get-started/locally/) before installing the package.

```bash
git clone https://github.com/qiulin13145/QuantForge.git
cd QuantForge
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install '.[data]'
```

### Run a search

Copy the [production configuration](configs/production.json) to `configs/local.json`. Set paths to both local models and their [tokenized inputs and evaluation data](docs/data.md). The proposer and coder use an OpenAI-compatible Chat Completions API.

| Environment variable | Purpose |
|:--|:--|
| `OPENAI_API_KEY` | Provider credentials |
| `QUANTFORGE_PROPOSER_MODEL` | Model that proposes and interprets experiments |
| `QUANTFORGE_CODER_MODEL` | Model that implements the proposed edits |
| `QUANTFORGE_API_BASE` | Optional endpoint override |

Set `api.proposer.tokenizer` to a local tokenizer JSON matching the proposer. Removing this field uses a byte limit and changes the input budget. Check JSON mode, seed and reasoning-effort support in your provider settings. **Search calls can incur API charges.** Start with one step, audit the decisions offline, then evaluate the exported program.

```bash
quantforge search --config configs/local.json --run runs/discovery --steps 1
quantforge audit --run runs/discovery
quantforge evaluate --config configs/local.json --program runs/discovery/best.py
```

Run the first command again without `--steps 1` to continue. Keep the run directory private. It contains API requests and run data. Use `quantforge usage --run runs/discovery` to inspect [costs](docs/search.md#measuring-inference-cost). See the [search protocol](docs/search.md) for control selection, transfer checks, budgets and recovery.

### Quantize with HiRes

Use HiRes independently with a local Hugging Face model and a [calibration tensor](docs/data.md) of 128 windows × 2,048 tokens. No API key or search run is required.

```bash
hires quantize --model models/Qwen3-4B \
  --calibration data/Qwen3-4B/calib_c4_n128_l2048_s0.pt \
  --output checkpoints/hires --trial paper

hires generate --checkpoint checkpoints/hires \
  --prompt "Explain quantization." --length 64
```

Select a [diagonal trial rule](docs/hires.md#choosing-the-diagonal-trial-rule) explicitly. The example follows the one-code trial formula. Use `--trial frozen` for the archived evaluation recipe. These choices can produce different checkpoints.

The default device is CUDA. Add `--device cpu` to both commands for the reference CPU path. With CUDA and Triton, add `--optimized` to `hires generate` for fused kernels or `--optimized --graph` for fixed-length CUDA Graph decoding.

<details>
<summary><strong>Inside HiRes</strong> · Three stages, storage and inference</summary>

| Stage | What the code does |
|:--|:--|
| I · [Geometry](src/hires/geometry.py) | Transforms activation blocks and applies the paired inverse to weights. |
| II · [Weights](src/hires/feedback.py) and [activations](src/hires/one_code.py) | Compensates weight rounding errors and refines one activation code per block when beneficial. |
| III · [Recovery](src/hires/recovery.py) | Fits attention and MLP residual corrections using next-token distributions and applies them before the final normalization. |

The [checkpoint format](src/hires/checkpoint.py) packs two E2M1 values per byte, shares one E8M0 exponent per 32 values and compresses auxiliary tensors losslessly. The KV cache stays in BF16. The [HiRes guide](docs/hires.md) covers model support, [Triton kernels](src/hires/kernels.py) and [CUDA Graph replay](src/hires/graph.py).

</details>

## Citation

```bibtex
@article{shang2026quantforge,
  title={QuantForge: Discovering Residual Decompositions for MXFP4 Post-Training Quantization},
  author={Shang, Qiulin and Wu, Zhoutong and Hu, Jie and Yuan, Kun},
  journal={arXiv preprint arXiv:2609.34680},
  year={2026}
}
```

Code is released under the [MIT License](LICENSE). Models and datasets have their own terms.
