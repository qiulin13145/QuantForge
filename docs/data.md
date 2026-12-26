# Inputs

HiRes accepts a local Hugging Face checkpoint and a PyTorch integer tensor containing 128 calibration windows of 2,048 tokens, or a list of equivalent windows. Use trusted local files. A tokenizer and its model must be from the same revision.

For QuantForge, prepare separate caches for the visible and transfer tokenizers. The following command operates on one local tokenizer and three local input files.

```bash
hires prepare --model models/Qwen3-4B --data data/raw --output data/Qwen3-4B
```

| File in the input directory | Purpose |
|---|---|
| `c4-train.00000-of-01024.json.gz` | Calibration, seed 0 |
| `c4-validation.00000-of-00008.json.gz` | C4 perplexity, seed 42 |
| `test.parquet` | WikiText-2 raw test text in original order |

[Window selection](../src/_mxcore/data.py) draws a document index and then an offset using a CPU PyTorch generator. It skips short documents. C4 evaluation uses 64 windows. WikiText-2 uses full nonoverlapping windows after joining the text column with two newlines.

The [search scorer](../src/quantforge/search/scoring.py) also needs `arc_challenge/validation.parquet` under each configured task root. Supply the 299 validation rows with original question, choices, labels and answer keys. It scores answers using mean continuation log probability. Perplexity uses all next-token positions within each window.

For perplexity the damage is the quantized value divided by its BF16 reference minus one. For accuracy it is one minus that ratio. Fit-3 is half the sum of mean and maximum damage across WikiText-2, C4 and ARC-Challenge. The score retains negative damage. Lower is better. The worker reads local files offline. Cache dimensions alone cannot establish dataset provenance.
