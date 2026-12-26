# HiRes

HiRes quantizes the Q, K, V, output, gate, up and down projections in every decoder block. The embedding, normalizations, output head and KV cache keep BF16 precision. The implementation targets the Hugging Face Qwen3, Llama, Mistral and OLMo-2 decoder layouts. It expects dense projection inputs divisible by 32 and SDPA attention.

## Build

[The layer driver](../src/hires/quantize.py) captures BF16 calibration inputs from the already quantized prefix. Each layer is rebuilt and replayed before the next layer is processed. Construction needs enough device memory for one decoded model plus workspace, and enough host RAM for model weights and calibration activations. A full build uses a local temporary directory on the same filesystem as its output. Existing checkpoints are never overwritten.

```python
from hires import quantize, load_checkpoint
from hires.quantize import tokens

cal = tokens("data/Qwen3-8B/calib_c4_n128_l2048_s0.pt")
bundle = quantize("models/Qwen3-8B", cal, "checkpoints/Qwen3-8B", trial="paper")
model = load_checkpoint(bundle, device="cuda", optimized=True)
```

Use `--teacher-device cuda:1` to place the teacher's target extraction on another visible GPU. Use `CUDA_VISIBLE_DEVICES` to select a GPU. A model and its hooks stay on the device chosen at load time. Each instance is intended for one request stream at a time.

## Stage I · Geometry

[Geometry](../src/hires/geometry.py) applies a fixed interleave before grouping channels. [Block algebra](../src/hires/algebra.py) constructs a determinant-normalized SPD reference from activation and inverse weight statistics. The reference uses power 0.75. [The shear solver](../src/hires/shear.py) fits paired symmetric and antisymmetric perturbations under two calibration folds and normalizes the determinant.

Eight deterministic sign patterns are compared per block. The identity wins ties. A change must improve both calibration folds. A bounded zero-sum log-scale vector balances eight groups of four coordinates. The paired inverse acts on weights. This keeps the pre-quantization operator invariant up to floating-point rounding.

### Choosing the diagonal trial rule

The CLI and Python builder require an explicit choice. Both modes use the final one-code A4 rule in a full build. They differ **before** weight reconstruction, when selecting the diagonal scale.

| Build choice | Scoring the full, half and identity trials | Resolved rule in `hires.json` |
| --- | --- | --- |
| `--trial paper` | Fixed pre-scale reference and one-code activation scoring for the full algorithm. Standalone Stage I uses nearest activations. | `one-code` or `nearest` |
| `--trial frozen` | Nearest activations, FP16 intermediate rounding on the scaled trials and the corresponding per-trial target. | `frozen` |

The archived seven-model evaluation implementation uses the **frozen** rule. The **paper** choice implements the one-code trial formula in the algorithm description. They can select different scales and produce different downstream weights. Scores measured with the former cannot be attributed to the latter without a new evaluation. This distinction concerns diagonal trials only.

Blocks with an undefined risk ratio retain identity scaling. New v3 checkpoints require both `trial_request` and the resolved `trial`. Loading checks consistency. Older checkpoints may lack the request field. For comparisons, record both fields, the stage and whether the geometry was fixed.

## Stage II · Discrete weights and one-code activations

[The codec](../src/_mxcore/mx.py) chooses a shared E8M0 exponent per 32 values. Nonzero blocks use the clipped integer `floor(log2(max(abs(x)))) - 2`. Zero blocks use −127. E2M1 magnitudes are 0, 0.5, 1, 1.5, 2, 3, 4 and 6. Midpoint ties select the larger magnitude.

[Feedback](../src/hires/feedback.py) averages two ridge-regularized moments from ordinary and row-normalized activations. Conditional importance orders blocks and their coordinates. The inverse metric drives causal error propagation. Three refinement sweeps accept a simultaneous row update only when the full quadratic loss decreases.

[One-code A4](../src/hires/one_code.py) keeps the block exponent fixed. For transformed weight `W` and decoded weight `Q` it computes block statistics `G = QᵀQ` and `K = Qᵀ(W−Q)`. Starting with nearest `q`, the gradient term is `G(q−x) − Kx`. Scoring a coordinate displacement `δ` requires only `2δgᵢ + δ²Gᵢᵢ`. A strict improvement can replace at most one code per block. No change wins zero-cost ties.

## Stage III · Terminal recovery

[Recovery](../src/hires/recovery.py) uses windows 1–64 to fit fold-consistent residual directions, 65–96 for next-token risk fitting, and 97–128 for internal checks. It follows the actual residual additions, including OLMo-2's post-normalized branches. The attention and MLP directions accumulate separately in BF16. The final correction is injected once before the last normalization.

The solver minimizes the larger of two normalized quadratic changes for full-vocabulary and teacher Top-2 KL. It evaluates both endpoints, zero, and 48 bisection candidates within the coefficient box. A boundary solution is valid. The final windows never select coefficients.

## Storage and execution

[Checkpoint I/O](../src/hires/checkpoint.py) stores two E2M1 codes per byte and one biased exponent per block. Each layer is a SafeTensors file. Byte-plane shuffling and lossless compression preserve FP32 auxiliary tensors. The loader reconstructs `G` from decoded W4, checks file digests and restores tied embeddings. Keep the manifest and the full directory together.

[The accelerated path](../src/hires/kernels.py) groups projections that consume the same input. Every projection retains its own matrices, scales and code choice. The single-token kernel uses warp-level reductions. The tiled prefill kernel uses IEEE FP32 products. Unaligned row counts use the original matrix dimensions to preserve the reduction order. Hidden sizes 4096 and 5120 additionally use fused terminal recovery. Reference operations cover other supported widths.

[Segmented replay](../src/hires/graph.py) captures fixed-shape operations and executes variable-length SDPA on growing BF16 keys and values. Capture temporarily intercepts the Transformers SDPA dispatcher. Use an isolated process, a single unpadded prompt, full-context attention and greedy fixed-length decoding. Ordinary generation supports EOS stopping. Graph generation returns the requested token count.

Use `hires generate --checkpoint PATH --prompt TEXT --optimized --graph --length 128` for graph decoding. CUDA Graph replay assumes a single unpadded prompt and fixed generation count. The ordinary path honors EOS.
