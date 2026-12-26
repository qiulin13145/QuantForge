"""Per-run measurement. No request headers or provider secrets are logged."""

import json
import os
import time
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from ..protocol import require


def append(path, event):
    with path.open("a") as f:
        print(json.dumps(event, allow_nan=False), file=f, flush=True)
        os.fsync(f.fileno())


def entries(path):
    if path.exists():
        with path.open() as f:
            for line in f:
                yield json.loads(line)


@contextmanager
def session(root):
    path = Path(root) / "sessions.jsonl"
    ident = uuid4().hex
    start = time.monotonic()
    append(path, {"begin": ident, "utc": time.time()})
    success = False
    try:
        yield
        success = True
    finally:
        append(
            path,
            {
                "end": ident,
                "utc": time.time(),
                "seconds": time.monotonic() - start,
                "success": success,
            },
        )


def timing(root):
    starts = {}
    closed = {}
    for x in entries(Path(root) / "sessions.jsonl"):
        if "begin" in x:
            require(x["begin"] not in starts, "Duplicate session start")
            starts[x["begin"]] = x["utc"]
        else:
            require(x["end"] in starts and x["end"] not in closed, "Unexpected session completion")
            closed[x["end"]] = x
    return {
        "invocations": len(starts),
        "failed": sum(not x["success"] for x in closed.values()),
        "unfinished": len(starts.keys() - closed.keys()),
        "active_seconds": sum(x["seconds"] for x in closed.values()) if closed else None,
        "elapsed_including_pauses_seconds": max(x["utc"] for x in closed.values())
        - min(starts.values())
        if closed and closed.keys() == starts.keys()
        else None,
    }


def attempts(root):
    # Pair each durable pre-dispatch record with the corresponding result.
    # A killed process leaves an unresolved attempt, never a free retry.
    pending = {}
    seen = set()
    for row in entries(Path(root) / "usage.jsonl"):
        if row.get("event") == "begin":
            require(row["id"] not in seen, "Repeated attempt")
            seen.add(row["id"])
            pending[row["id"]] = row
        else:
            if "id" in row:
                opening = pending.pop(row["id"], None)
                require(
                    opening is not None
                    and all(
                        opening.get(k) == row.get(k)
                        for k in ("role", "phase", "attempt", "call", "seed")
                    ),
                    "Unmatched attempt completion",
                )
            yield row
    yield from pending.values()


def summarize(rows):
    data = {
        "calls": 0,
        "attempts": 0,
        "retries": 0,
        "errors": 0,
        "unfinished": 0,
        "http_seconds": 0.0,
    }
    names = ("input", "output", "cached", "reasoning")
    sums = dict.fromkeys(names, 0)
    missing = dict.fromkeys(names, 0)
    for x in rows:
        data["attempts"] += 1
        data["calls"] += int(x["attempt"] == 0)
        data["retries"] += int(x["attempt"] > 0)
        data["errors"] += int("error" in x)
        data["unfinished"] += int(x.get("event") == "begin")
        data["http_seconds"] += x.get("seconds", 0.0)
        u = x.get("usage") or {}
        vals = (
            u.get("prompt_tokens"),
            u.get("completion_tokens"),
            (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
            (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        )
        for k, v in zip(names, vals, strict=True):
            if type(v) is int and v >= 0:
                sums[k] += v
            else:
                missing[k] += 1
    data["reported_tokens"] = sums
    data["missing_attempts"] = missing
    data["tokens"] = {k: sums[k] if not missing[k] else None for k in names}
    return data


def totals(root):
    rows = list(attempts(root))
    return {
        "overall": summarize(rows),
        "roles": {r: summarize(x for x in rows if x["role"] == r) for r in ("proposer", "coder")},
        "phases": {
            p: summarize(x for x in rows if x["phase"] == p)
            for p in ("choose", "plan", "code", "analyze")
        },
        "wall_time": timing(root),
    }


def reserve(path, settings, row):
    # One run has one writer. The attempt cap counts retries too. The token
    # threshold is checked between requests, never a guarantee on the last call.
    limit = settings.get("max_api_attempts")
    threshold = settings.get("stop_after_tokens")
    if limit is not None or threshold is not None:
        usage = summarize(attempts(path.parent))
        if limit is not None:
            require(
                type(limit) is int and 0 < limit and usage["attempts"] < limit,
                "API attempt limit reached or invalid",
            )
        if threshold is not None:
            tokens = usage["tokens"]
            require(
                tokens["input"] is not None and tokens["output"] is not None,
                "API usage missing. Cannot enforce token threshold",
            )
            require(
                type(threshold) is int and tokens["input"] + tokens["output"] < threshold,
                "API token stop threshold reached or invalid",
            )
    append(path, dict(row, event="begin"))
