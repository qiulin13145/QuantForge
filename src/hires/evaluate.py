"""Unrounded held-out metrics. BF16 references must use the identical data and tokenizer."""

import math
import re
import statistics
from pathlib import Path

import torch

from .data import C4, WIKI
from .quantize import tokens

TASKS = ("wikitext2", "c4", "arc_challenge", "arc_easy", "hellaswag", "piqa", "winogrande")
COUNTS = (None, 64, 299, 2376, 10042, 1838, 1267)


def fit(values, baseline):
    if set(values) != set(baseline) or not values:
        raise ValueError("Incomplete reference")
    damage = {k: (v / baseline[k] - 1) * (1 if k in TASKS[:2] else -1) for k, v in values.items()}
    return 0.5 * (statistics.mean(damage.values()) + max(damage.values()))


def requests(task, rows):
    for row in rows:
        if task.startswith("arc_"):
            choices = row["choices"]
            yield (
                "Question: " + row["question"] + "\nAnswer:",
                list(choices["text"]),
                list(choices["label"]).index(str(row["answerKey"])),
            )
        elif task == "hellaswag":
            text = row["activity_label"] + ": " + row["ctx_a"] + " " + row["ctx_b"].capitalize()
            yield (
                _clean_hellaswag(text),
                [_clean_hellaswag(v) for v in row["endings"]],
                int(row["label"]),
            )
        elif task == "piqa":
            yield (
                "Question: " + row["goal"] + "\nAnswer:",
                [row["sol1"], row["sol2"]],
                int(row["label"]),
            )
        elif task == "winogrande":
            a, b = row["sentence"].split("_", 1)
            yield a, [row["option1"] + b, row["option2"] + b], int(row["answer"]) - 1
        else:
            raise ValueError(task)


def _clean_hellaswag(text: str) -> str:
    text = text.strip().replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ")


def _token_pair(tokenizer, context: str, choice: str):
    continuation = choice if context.endswith((" ", "\n", "\t")) else " " + choice
    context_ids = tokenizer(context, add_special_tokens=False).input_ids
    continuation_ids = tokenizer(continuation, add_special_tokens=False).input_ids
    if not context_ids:
        context_ids = [tokenizer.bos_token_id or tokenizer.eos_token_id]
    return context_ids + continuation_ids, len(context_ids), len(continuation_ids)


def score_multiple_choice(model, tokenizer, requests, device, batch_size=8):
    encoded = [
        _token_pair(tokenizer, ctx, choice) for ctx, options, _ in requests for choice in options
    ]
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    scores = []

    with torch.inference_mode():
        for start in range(0, len(encoded), batch_size):
            batch = encoded[start : start + batch_size]
            maximum = max(len(ids) for ids, _, _ in batch)
            input_ids = torch.full((len(batch), maximum), pad, dtype=torch.long, device=device)
            attention = torch.zeros_like(input_ids)
            for index, (ids, _, _) in enumerate(batch):
                input_ids[index, : len(ids)] = torch.tensor(ids, device=device)
                attention[index, : len(ids)] = 1
            # Keep the full model output in its native dtype.  Casting and
            # normalizing [batch, full_sequence, vocabulary] in float32 can
            # consume several extra GiB for large vocabularies.  The metric
            # only needs continuation positions, so select those positions
            # first and apply the identical float32 log-softmax there.
            logits = model(input_ids=input_ids, attention_mask=attention, use_cache=False).logits
            for index, (_ids, ncontext, ncontinuation) in enumerate(batch):
                target = input_ids[index, ncontext : ncontext + ncontinuation]
                positions = torch.arange(ncontext - 1, ncontext + ncontinuation - 1, device=device)
                selected = logits[index, positions, :].float()
                values = torch.log_softmax(selected, dim=-1).gather(1, target[:, None]).squeeze(1)
                scores.append((float(values.sum()), float(values.mean())))
            del input_ids, attention, logits
    cursor = correct = correct_norm = 0
    for _context, choices, gold in requests:
        row = scores[cursor : cursor + len(choices)]
        cursor += len(choices)
        correct += max(range(len(row)), key=lambda index: row[index][0]) == gold
        correct_norm += max(range(len(row)), key=lambda index: row[index][1]) == gold

    return correct / len(requests), correct_norm / len(requests)


@torch.inference_mode()
def evaluate(model, tokenizer, cache, tasks=None, suite="fit7", limit=None):
    cache = Path(cache)
    results = {}
    for i, name in enumerate(TASKS[: {"fit3": 3, "fit7": 7, "wt2": 1}[suite]]):
        if i < 2:
            ids = tokens(cache / (WIKI if i == 0 else C4))
            if limit is None and (
                ids.shape[1] != 2048
                or (i == 1 and len(ids) != 64)
                or (i == 0 and len(ids) not in (141, 146, 163))
            ):
                raise ValueError(f"Incomplete {name} token cache")
            nll = 0.0
            for x in ids[:limit]:
                x = x.to(model.device)
                logits = model(input_ids=x[None], use_cache=False).logits[0].float()
                nll += float(torch.nn.functional.cross_entropy(logits[:-1], x[1:], reduction="sum"))
                del logits
            results[name] = math.exp(nll / (len(ids[:limit]) * (ids.size(1) - 1)))
        else:
            import pyarrow.parquet as pq

            rows = pq.read_table(Path(tasks) / name / "validation.parquet").to_pylist()
            if limit is None and len(rows) != COUNTS[i]:
                raise ValueError(f"Incomplete {name} split")
            acc, norm = score_multiple_choice(
                model, tokenizer, list(requests(name, rows[:limit])), model.device
            )
            results[name] = acc if name == "winogrande" else norm
    if not all(math.isfinite(x) for x in results.values()):
        raise ValueError("Nonfinite evaluation")
    return results
