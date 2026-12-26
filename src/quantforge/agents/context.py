"""Bound serialized API inputs. Never trim the active source or registered change."""

import json

from ..protocol import require
from .prompts import messages


def bounded(phase, context, options, *, reserve=0, memory_reserve=0):
    opts = options.get("coder" if phase == "code" else "proposer", {})

    def encode(x):
        return json.dumps(x, sort_keys=True, allow_nan=False)

    path = opts.get("tokenizer")
    if path:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(path)
        # Count the entire serialized input even if inference defaults truncate it.
        tokenizer.no_truncation()
        tokenizer.no_padding()

        def count(s):
            return len(tokenizer.encode(s, add_special_tokens=False).ids)
    else:

        def count(s):
            return len(s.encode("utf-8"))

    data = dict(context)
    budget = options.get("input_limit", 65536) - reserve
    allowance = options.get("memory_limit", 16384) - memory_reserve
    keys = (
        "queue",
        "recent",
        "residual",
        "scores",
        "proposal",
        "previous",
        "correction",
        "matches",
        "labels",
    )
    for k in ("queue", "recent"):
        if k in data:
            data[k] = list(data[k])
    while True:
        history = {k: data[k] for k in keys if k in data}
        packet = messages(phase, data)
        if count(encode(history)) <= allowance and count(encode(packet)) <= budget:
            return packet
        if data.get("recent"):
            data["recent"].pop(0)
        elif len(data.get("queue", [])) > 1:
            data["queue"].pop()
        elif "largest" in data:
            del data["largest"]
        elif "sites" in data:
            del data["sites"]
        elif "previous" in data:
            del data["previous"]
        elif "correction" in data:
            del data["correction"]
        else:
            require(False, "Required prompt or obligation exceeds the configured allowance")
