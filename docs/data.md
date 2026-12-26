# Data and evaluation

Keep each model and tokenizer in a local Hugging Face directory. Use the same revision for calibration, BF16 references and quantization. Provide the following input files under `data/raw`.

| File | Source |
|---|---|
| `c4-train.00000-of-01024.json.gz` | English C4, first training shard |
| `c4-validation.00000-of-00008.json.gz` | English C4, first validation shard |
| `test.parquet` | WikiText-2 raw test split, original row order and text column |

```bash
hires prepare --model models/Qwen3-4B --data data/raw --output data/Qwen3-4B
hires prepare --model models/Llama-3.1-8B --data data/raw --output data/Llama-3.1-8B
```

[Window selection](../src/hires/data.py) uses a CPU PyTorch generator. Calibration draws 128 training windows with seed 0. C4 evaluation draws 64 validation windows with seed 42. Both use a length of 2048. Each draw samples a document index, skips documents with at most 2048 tokens, then samples the starting position. WikiText-2 joins rows with two newlines and retains complete non-overlapping 2048-token windows. Reuse identical token caches across candidates.

## Multiple choice

Use one Parquet file per task under `data/eval_tasks/<task>/validation.parquet`. The uniform file name identifies the evaluation input. Select the split in this table when preparing the files. Keep original field names and row order.

| Directory | Dataset and split | Count | Required columns |
|---|---|---:|---|
| `arc_challenge` | AI2 ARC-Challenge validation | 299 | question, choices (label, text), answerKey |
| `arc_easy` | AI2 ARC-Easy test | 2,376 | question, choices (label, text), answerKey |
| `hellaswag` | HellaSwag validation | 10,042 | ctx_a, ctx_b, activity_label, endings, label |
| `piqa` | PIQA validation | 1,838 | goal, sol1, sol2, label |
| `winogrande` | WinoGrande XL validation | 1,267 | sentence, option1, option2, answer |

The model-scale search needs only ARC-Challenge and the two perplexity caches for Fit-3. The RTN mode needs only the calibration and WikiText-2 caches. Load only trusted local inputs. Download and use the models and corpora under their own terms.

## Metrics

[Scoring](../src/hires/evaluate.py) computes next-token cross-entropy over all positions except the first token of each window. Multiple-choice scoring uses zero-shot conditional log likelihood, normalized by continuation token count for ARC, HellaSwag and PIQA. WinoGrande uses unnormalized sums.

For each task the relative damage is `quantized / BF16 − 1` for perplexity or `1 − quantized / BF16` for accuracy. Improvements retain their negative sign. Fit is half the mean damage plus half the worst damage. Fit-3 uses WikiText-2, C4 and ARC-Challenge. Fit-7 adds ARC-Easy, HellaSwag, PIQA and WinoGrande. Lower is better. Never average rounded intermediate scores.

```bash
mkdir -p runs
hires evaluate --model models/Qwen3-8B --suite fit7 \
  --cache data/Qwen3-8B --tasks data/eval_tasks > runs/bf16.json
hires evaluate --checkpoint checkpoints/Qwen3-8B --suite fit7 \
  --cache data/Qwen3-8B --tasks data/eval_tasks --reference runs/bf16.json
```

Use `--limit` only to exercise the evaluation path on small fixtures. The CLI records the limit and checks the reference suite and limit. A valid comparison also requires identical model and dataset revisions.
