"""Segmented CUDA Graph replay with growing BF16 keys/values and unmodified SDPA.

Capture in an isolated single-request process. During capture only, the SDPA
dispatch entry is intercepted to cut the graph at each variable-length attention.
"""

import copy
import statistics
import time
from contextlib import contextmanager

import torch


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.inference_mode()
def eager(model, prompt, length):
    out = model(input_ids=prompt, use_cache=True, logits_to_keep=1)
    logits = [out.logits[:, -1]]
    ids = [logits[-1].argmax(-1, keepdim=True)]
    for _ in range(length - 1):
        out = model(
            input_ids=ids[-1], past_key_values=out.past_key_values, use_cache=True, logits_to_keep=1
        )
        logits.append(out.logits[:, -1])
        ids.append(logits[-1].argmax(-1, keepdim=True))
    return torch.cat(ids, 1), torch.stack(logits)


@contextmanager
def capture_stream(device):
    with torch.cuda.device(device):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        try:
            with torch.cuda.stream(stream):
                yield
        finally:
            torch.cuda.current_stream().wait_stream(stream)


class Replay:
    """Greedy fixed-count generation. Each replay starts with a fresh dynamic KV view."""

    @torch.inference_mode()
    def __init__(self, m, x):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as attention

        if x.ndim != 2 or x.shape[0] != 1 or not x.is_cuda:
            raise ValueError("Expected one CUDA prompt")
        if getattr(m.config, "sliding_window", None) and getattr(
            m.config, "use_sliding_window", True
        ):
            raise ValueError("Graph backend supports full-context causal attention only")
        if m.config._attn_implementation != "sdpa":
            raise ValueError("Expected SDPA")
        self.prompt = x.contiguous().clone()
        self.token = torch.zeros((1, 1), device=x.device, dtype=torch.long)
        self.slot = torch.full((1,), x.size(1), device=x.device, dtype=torch.long)
        self.model = m

        def prompt():
            o = m(input_ids=self.prompt, use_cache=True, logits_to_keep=1)
            return o.logits[:, -1], o.past_key_values

        def step():
            return m(
                input_ids=self.token,
                use_cache=False,
                position_ids=self.slot.view(1, 1),
                logits_to_keep=1,
            ).logits[:, -1]

        with capture_stream(x.device):
            for _ in range(2):
                prompt()
                step()
            now()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                self.head, self.source = prompt()
                self.token.copy_(self.head.argmax(-1, keepdim=True))
                self.slot.fill_(x.size(1))
            self.graph.replay()
            now()
            pool = torch.cuda.graph_pool_handle()
            self.pieces = []
            self.layers = []
            self.sdpa = attention["sdpa"]

            def begin():
                graph = torch.cuda.CUDAGraph()
                graph.capture_begin(pool=pool)
                self.pieces.append(graph)

            def split(mod, q, k, v, attention_mask=None, **kw):
                self.pieces[-1].capture_end()
                if not q.shape[2] == k.shape[2] == v.shape[2] == 1:
                    raise ValueError("Invalid single-token trace")
                kw["is_causal"] = False
                buf = torch.empty_like(q.transpose(1, 2), memory_format=torch.contiguous_format)
                self.layers.append((mod, q, k, v, kw, buf))
                begin()
                return buf, None

            attention["sdpa"] = split
            try:
                begin()
                self.logits = step()
                self.token.copy_(self.logits.argmax(-1, keepdim=True))
                self.slot.add_(1)
                self.pieces[-1].capture_end()
            finally:
                if torch.cuda.is_current_stream_capturing():
                    self.pieces[-1].capture_end()
                attention["sdpa"] = self.sdpa
            if len(self.layers) != len(m.model.layers):
                raise RuntimeError("Incomplete attention capture")

    @torch.inference_mode()
    def run(self, length, collect=True):
        if length < 2:
            raise ValueError("Request at least two tokens")
        self.graph.replay()
        kv = copy.copy(self.source)
        kv.layers = [copy.copy(layer) for layer in self.source.layers]
        start = now()
        if collect:
            ids = [self.token.clone()]
            logits = [self.head.clone()]
        for _ in range(length - 1):
            for i, (mod, q, k, v, kwargs, buf) in enumerate(self.layers):
                self.pieces[i].replay()
                keys, vals = kv.update(k, v, i, {})
                y, _ = self.sdpa(mod, q, keys, vals, None, **kwargs)
                buf.copy_(y)
            self.pieces[-1].replay()
            if collect:
                ids.append(self.token.clone())
                logits.append(self.logits.clone())
        elapsed = now() - start
        expected = self.prompt.size(1) + length - 1
        if (
            self.slot.item() != expected
            or kv.get_seq_length() != expected
            or self.source.get_seq_length() != self.prompt.size(1)
        ):
            raise RuntimeError("Invalid cache growth")
        if collect:
            return torch.cat(ids, 1), torch.stack(logits)
        return elapsed * 1000 / (length - 1)


@torch.inference_mode()
def benchmark(model, x, length=128, repeats=3):
    """Verify exact tokens/logits before reporting steady-state decode and full forward."""
    if repeats <= 0:
        raise ValueError("Expected positive repeat count")
    reference = eager(model, x, length)
    rt = Replay(model, x)
    actual = rt.run(length)
    if not all(torch.equal(a, b) for a, b in zip(reference, actual)):
        raise RuntimeError("Graph and eager decoding disagree")
    del reference, actual
    torch.cuda.reset_peak_memory_stats()
    decode = [rt.run(length, False) for _ in range(repeats)]
    peak = torch.cuda.max_memory_allocated()
    del rt
    with capture_stream(x.device):

        def full():
            return model(input_ids=x, use_cache=False).logits

        for _ in range(2):
            ref = full()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = full()
        graph.replay()
        if not torch.equal(ref, out):
            raise RuntimeError("Forward replay mismatch")
        del ref
        for _ in range(10):
            graph.replay()
        values = []
        for _ in range(repeats):
            start = now()
            graph.replay()
            values.append((now() - start) * 1000)
    return {
        "decode_ms_per_token": statistics.median(decode),
        "full_forward_ms": statistics.median(values),
        "peak_decode_bytes": peak,
        "generated_tokens": length,
        "prompt_tokens": x.size(1),
        "repeats": repeats,
    }
