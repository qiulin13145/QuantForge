"""OpenAI-compatible Chat Completions transport. No interactive or CLI fallback."""

import json
import os
import time
from pathlib import Path

import httpx

from ..protocol import require
from .context import bounded


class API:
    def __init__(self, settings, folder):
        self.settings = settings
        self.path = Path(folder) / "usage.jsonl"

    def ask(self, phase, context, seed):
        role = "coder" if phase == "code" else "proposer"
        opts = self.settings[role]
        key = os.environ.get(opts.get("key_env", "OPENAI_API_KEY"))
        require(key, "API key environment variable missing")
        url = opts.get("base_url", "https://api.openai.com/v1").rstrip("/") + "/chat/completions"
        target = httpx.URL(url)
        require(
            target.scheme == "https"
            or (target.scheme == "http" and target.host in ("127.0.0.1", "localhost", "::1")),
            "Use HTTPS or loopback",
        )
        body = {
            "model": opts["model"],
            "messages": bounded(phase, context, self.settings),
            "response_format": {"type": "json_object"},
        }
        for k in ("reasoning_effort", "temperature", "max_completion_tokens"):
            if k in opts:
                body[k] = opts[k]
        if opts.get("send_seed"):
            body["seed"] = seed
        for attempt in range(3):
            usage = {
                "role": role,
                "phase": phase,
                "attempt": attempt,
                "model": opts["model"],
                "seed": body.get("seed"),
                "usage": None,
            }
            try:
                response = httpx.post(
                    url,
                    json=body,
                    headers={"Authorization": "Bearer " + key},
                    timeout=self.settings.get("timeout", 300),
                )
                usage.update(
                    status=response.status_code, request_id=response.headers.get("x-request-id")
                )
                response.raise_for_status()
                obj = response.json()
                usage.update(
                    usage=obj.get("usage"),
                    response_id=obj.get("id"),
                    model=obj.get("model", opts["model"]),
                )
                data = json.loads(obj["choices"][0]["message"]["content"])
                require(isinstance(data, dict), "Expected JSON object")
                json.dumps(data, allow_nan=False)
                return data
            except (
                httpx.TransportError,
                httpx.HTTPStatusError,
                ValueError,
                KeyError,
                IndexError,
                TypeError,
            ) as error:
                usage["error"] = type(error).__name__
                if isinstance(error, httpx.HTTPStatusError) and error.response.status_code not in (
                    408,
                    429,
                    500,
                    502,
                    503,
                    504,
                ):
                    raise
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
            finally:
                with self.path.open("a") as f:
                    print(json.dumps(usage), file=f, flush=True)
                    os.fsync(f.fileno())


def totals(folder):
    report = {}
    file = Path(folder) / "usage.jsonl"
    if file.exists():
        for line in file.read_text().splitlines():
            x = json.loads(line)
            t = report.setdefault(
                x["role"],
                {
                    "attempts": 0,
                    "unreported": 0,
                    "input": 0,
                    "output": 0,
                    "cached": 0,
                    "reasoning": 0,
                },
            )
            u = x["usage"] or {}
            t["attempts"] += 1
            t["unreported"] += int("prompt_tokens" not in u or "completion_tokens" not in u)
            t["input"] += u.get("prompt_tokens", 0)
            t["output"] += u.get("completion_tokens", 0)
            t["cached"] += (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            t["reasoning"] += (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
    return report
