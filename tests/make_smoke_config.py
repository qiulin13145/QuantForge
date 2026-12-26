"""Build two small, local random LMs and synthetic data for CLI plumbing tests."""

import argparse
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from hires.data import C4, CALIBRATION, WIKI


def build(root):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=False)
    api = {
        role: {
            "model_env": "QUANTFORGE_" + role.upper() + "_MODEL",
            "base_url_env": "QUANTFORGE_API_BASE",
        }
        for role in ("coder", "proposer")
    }
    config = {
        "mode": "production",
        "api": api,
        "seed": 0,
        "rounds": 2,
        "budget": 10,
        "smoke_limit": 2,
        "device": "cpu",
    }
    for index, role in enumerate(("visible", "transfer")):
        directory = root / role
        torch.manual_seed(111 + index)
        vocab = {"[UNK]": 0, "[PAD]": 1, "answer": 2, "yes": 3, "no": 4}
        vocab.update({f"item{i}": i for i in range(5, 256)})
        cfg = LlamaConfig(
            vocab_size=len(vocab),
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
        LlamaForCausalLM(cfg).bfloat16().save_pretrained(directory)
        tokenizer = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()
        PreTrainedTokenizerFast(
            tokenizer_object=tokenizer, unk_token="[UNK]", pad_token="[PAD]"
        ).save_pretrained(directory)
        for name in [C4, WIKI, CALIBRATION]:
            torch.save(torch.randint(0, len(vocab), (8, 64)), directory / name)
        tasks = directory / "arc_challenge"
        tasks.mkdir()
        table = pa.Table.from_pylist(
            [
                {
                    "question": "answer",
                    "choices": {"label": ["A", "B"], "text": ["yes", "no"]},
                    "answerKey": label,
                }
                for label in ("A", "B")
            ]
        )
        pq.write_table(table, tasks / "validation.parquet")
        config[role] = {key: str(directory) for key in ("path", "tasks", "cache")}
    path = root / "config.json"
    path.write_text(json.dumps(config, indent=2))
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder")
    print(build(parser.parse_args().folder))
