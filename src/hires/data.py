"""Recreate the immutable calibration and held-out token windows from local shards."""

from pathlib import Path

import torch

CALIBRATION = "calib_c4_n128_l2048_s0.pt"
WIKI = "eval_wikitext2_l2048_n0.pt"
C4 = "eval_c4_l2048_n64.pt"


def windows(rows, tokenizer, count, seed):
    gen = torch.Generator().manual_seed(seed)
    result = []
    for _ in range(200 * count):
        i = int(torch.randint(0, len(rows), (1,), generator=gen))
        ids = tokenizer(rows[i]["text"], return_tensors="pt").input_ids
        if ids.shape[1] <= 2048:
            continue
        s = int(torch.randint(0, ids.shape[1] - 2048, (1,), generator=gen))
        result.append(ids[:, s : s + 2048].clone())
        if len(result) == count:
            return result
    raise ValueError("Not enough long C4 documents")


def prepare(model, root, output, calibration_seed=0):
    import pyarrow.parquet as pq
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model)
    root = Path(root)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for file, seed, n, dest in [
        (
            "c4-train.00000-of-01024.json.gz",
            calibration_seed,
            128,
            f"calib_c4_n128_l2048_s{calibration_seed}.pt",
        ),
        ("c4-validation.00000-of-00008.json.gz", 42, 64, C4),
    ]:
        rows = load_dataset("json", data_files=str(root / file), split="train")
        torch.save(windows(rows, tok, n, seed), output / dest)
    wt = pq.read_table(root / "test.parquet", columns=["text"])["text"].to_pylist()
    ids = tok("\n\n".join(wt), return_tensors="pt").input_ids
    torch.save([x.clone() for x in ids.split(2048, dim=1) if x.shape[1] == 2048], output / WIKI)
