"""Isolated Python experiments and task scoring."""

import contextlib
import hashlib
import json
import sys
import time
from pathlib import Path
from types import ModuleType

import torch

from _mxcore import mx
from _mxcore.data import CALIBRATION
from _mxcore.io import model_load, tokens
from _mxcore.layers import mods

if __package__:
    from .protocol import test, upstream
    from .scoring import evaluate, fit
else:
    from protocol import test, upstream
    from scoring import evaluate, fit


def decode(c, e, shape):
    if not (
        c.shape == shape
        and c.dtype == torch.uint8
        and e.dtype == torch.int16
        and e.shape == (*shape[:-1], shape[-1] // 32)
        and (c <= 15).all()
        and (e.int().abs() <= 127).all()
    ):
        raise ValueError("Invalid Block-32 codes or exponents")
    q = mx.decode_codes(c.unflatten(-1, (-1, 32)), e).reshape(shape).bfloat16()
    if not torch.isfinite(q).all():
        raise ValueError("Nonfinite operand")
    return q


def timed(device, operation):
    def clock():
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)
        return time.perf_counter()

    start = clock()
    try:
        result = operation()
        json.dumps(result, allow_nan=False)
    except Exception as exc:  # noqa: BLE001 - a failed local intervention still consumes a call
        result = {"failed": f"{type(exc).__name__}: {exc}"[:300]}
    return dict(result, seconds=clock() - start)


def module(source):
    program = ModuleType("program")
    exec(compile(source, "program.py", "exec"), program.__dict__)  # noqa: S102
    program.build_id = upstream(source)
    return program


def encode(program, x, state):
    z, c, e = program.activate(x, state)
    a = decode(c, e, x.shape)
    if z.shape != x.shape or not torch.equal(e, mx.strict_exponents(z.unflatten(-1, (-1, 32)))):
        raise ValueError("Exponent must match the pre-round input")
    return z, a


class Lab:
    """A calibration-only workspace shared by the conditions of one registration."""

    def __init__(self, request):
        self.spec = request["model"]
        self.device = request["device"]
        self.windows = tokens(Path(self.spec["cache"]) / CALIBRATION)
        if self.windows.shape != (128, 2048) and not (
            request.get("smoke_limit") and len(self.windows) >= 2
        ):
            raise ValueError("Expected 128 calibration windows of length 2048")
        self.memo = {}
        self.cache = request.get("artifacts", {})
        self.site = (request.get("local") or {}).get("site")

    def model(self):
        return model_load(self.spec["path"])

    def fixture(self, site):
        """Share one original BF16 projection and two forward inputs across all local edits."""
        if site not in self.memo:
            i, name = site.split(".", 1)
            m = self.model().to(self.device)
            proj = mods(m.model.layers[int(i)])[name]
            inputs = []
            handle = proj.register_forward_pre_hook(
                lambda _, args: inputs.append(args[0].detach().clone())
            )
            for row in self.windows[:2]:
                m(row[None].to(self.device), use_cache=False)
            handle.remove()
            self.memo[site] = (torch.cat(inputs).flatten(0, 1), proj.weight.detach().clone())
        return tuple(t.clone() for t in self.memo[site])

    def build(self, program):
        model = self.model()
        names = {
            p: f"{i}.{n}" for i, b in enumerate(model.model.layers) for n, p in mods(b).items()
        }
        folder = self.cache.get(program.build_id)
        store = Path(folder) if folder else None
        cached = store and (store / "ready").is_file()

        def install(proj, x):
            site = names.pop(proj)
            if cached:
                data = torch.load(store / site, map_location=self.device, weights_only=True)
            else:
                data = program.fit(x, proj.weight.detach().clone())
                if store:
                    torch.save(data, store / site)
            c, e, state = data
            proj.weight.copy_(decode(c, e, proj.weight.shape))

            def hook(_, args):
                _, a = encode(program, args[0], state)
                return (a, *args[1:])

            proj.register_forward_pre_hook(hook)

        if cached:
            for p in list(names):
                install(p, None)
        else:
            program.quantize(model, self.windows, self.device, install)
        if names:
            raise ValueError("Install each projection exactly once")
        if store and not cached:
            (store / "ready").touch()
        model.to(self.device)
        if hasattr(program, "finalize"):
            program.finalize(model, self.windows, self.device)
        return model


def local_error(lab, program, second=False):
    x, w = lab.fixture(lab.site)
    codes, exponents, state = program.fit(x.clone(), w.clone())
    q = decode(codes, exponents, w.shape)
    x = x.chunk(2)[int(second)][:256]
    z, a = encode(program, x, state)

    def error(y, target):
        return float(
            (y.float() - target.float()).square().sum()
            / target.float().square().sum().clamp_min(1e-20)
        )

    return {
        "mse": error(a @ q.T, x @ w.T),
        "weight_mse": error(q, w),
        "activation_mse": error(a, z),
        "code_changes": int((a != mx.strict(z)).reshape(-1, 32).sum(-1).max()),
    }


def tasks(request, model):
    spec = request["model"]
    tokenizer = None
    if request["suite"] == "fit3":
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(spec["path"], local_files_only=True)
    return evaluate(
        model,
        tokenizer,
        spec["cache"],
        spec.get("tasks"),
        request["suite"],
        request.get("smoke_limit"),
    )


def score(request, lab, program):
    model = lab.build(program)
    values = tasks(request, model)
    score = fit(values, request["bf16"]) if request["suite"] == "fit3" else values["wikitext2"]
    ids = lab.windows[:1, :32].to(lab.device)
    out = model(input_ids=ids, use_cache=False).logits[0, -1].float().cpu()
    behavior = hashlib.sha256(out.numpy().tobytes()).hexdigest()
    return {"score": score, "behavior": behavior, "values": values}


@torch.inference_mode()
def run(request):
    torch.manual_seed(0)
    torch.set_num_threads(4)
    if request["kind"] == "bf16":
        return tasks(request, model_load(request["model"]["path"]).to(request["device"]))
    lab = Lab(request)
    local = request.get("local")
    source = request.get("source")
    if source is None:
        source = Path("candidate.py").read_text()
    if not local:
        return score(request, lab, module(source))
    experiment = module(local["experiment"])
    plan = local["plan"]

    def measure(text, probe=False, control=None):
        torch.manual_seed(0)
        p = module(text)
        if local["experiment"]:
            f = experiment.probe if probe else experiment.measure
            values = f(lab, p)
        else:
            values = local_error(lab, p, probe)
        row = {k: float(v) for k, v in values.items()}

        def field(name):
            return plan["conditions"][name].get("metric", plan["metric"])

        if control is not None:
            needed = {field(control)}
        elif probe and not plan.get("probe_only"):
            needed = {plan["probe"]["metric"]}
        else:
            needed = {field(k) for k in ("main", *local["controls"])}
            if not local["probe"] and plan.get("probe"):
                needed.add(plan["probe"]["metric"])
            if plan.get("entry"):
                needed.add(plan["entry"]["metric"])
        if missing := needed - row.keys():
            raise ValueError(f"Missing metrics: {sorted(missing)}")
        json.dumps(row, allow_nan=False)
        return row

    def pair(probe=False):
        return {"metrics": measure(source, probe), "reference": measure(local["parent"], probe)}

    def primary():
        result = pair(request["kind"] == "P")
        entry = plan.get("entry")
        if entry and not test(entry, result["metrics"]):
            result["entry_failure"] = "entry predicate failed"
        elif request["kind"] == "F":
            torch.manual_seed(0)
            result.update(score(request, lab, module(source)))
        return result

    result = timed(lab.device, primary)
    if "failed" in result:
        return {"entry_failure": result["failed"], "seconds": result["seconds"], "checks": {}}
    checks = result["checks"] = {}
    if local["probe"]:
        checks["P"] = timed(lab.device, lambda: pair(True))
    for name, text in sorted(local["controls"].items()):
        checks["C:" + name] = timed(
            lab.device, lambda text=text, name=name: {"metrics": measure(text, control=name)}
        )
    return result


if __name__ == "__main__":
    with contextlib.redirect_stdout(sys.stderr):
        result = run(json.load(sys.stdin))
    print(json.dumps(result, allow_nan=False))
