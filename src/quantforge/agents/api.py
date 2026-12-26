"""OpenAI-compatible Chat Completions transport. No interactive or CLI fallback."""

import json
import os
import time
from pathlib import Path
from uuid import uuid4

import httpx

from ..protocol import require
from .accounting import append, reserve, totals
from .context import bounded

__all__ = ["API", "totals"]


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
        call = uuid4().hex
        # The full transcript stays in the private workspace for new-run audits.
        transcript = self.path.parent / "requests"
        transcript.mkdir(exist_ok=True, mode=0o700)
        (transcript / (call + ".json")).write_text(json.dumps(body, allow_nan=False))
        for attempt in range(3):
            usage = {
                "role": role,
                "call": call,
                "id": uuid4().hex,
                "phase": phase,
                "attempt": attempt,
                "model": opts["model"],
                "seed": body.get("seed"),
                "usage": None,
            }
            reserve(self.path, self.settings, usage)
            start = time.monotonic()
            try:
                response = httpx.post(
                    url,
                    json=body,
                    headers={"Authorization": "Bearer " + key},
                    timeout=self.settings.get("timeout", 300),
                )
                usage["seconds"] = time.monotonic() - start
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
                usage.setdefault("seconds", time.monotonic() - start)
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
            finally:
                usage.setdefault("seconds", time.monotonic() - start)
                append(self.path, usage)
            time.sleep(2**attempt)
