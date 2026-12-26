"""Cost accounting is owned by the controller. A gate is one paired comparison."""

import json
import os
import subprocess
import sys
from pathlib import Path

from ..programs.tensor import signature
from ..protocol import require
from .store import canonical, key


def execution_id(identity, kind, source, parent=None, context=None):
    if context and context.get("prefix"):
        context = dict(context, prefix=signature(context["prefix"]))
    return key(
        [identity, kind, signature(source), None if parent is None else signature(parent), context]
    )


class MissingReference(RuntimeError):
    """No comparison was attempted. Resume after fixing the reference worker."""


class FailedEvaluation(RuntimeError):
    pass


def worker(request, timeout):
    # Never forward API or cloud credentials to evaluation processes.
    env = {
        k: os.environ[k]
        for k in (
            "PATH",
            "HOME",
            "CUDA_VISIBLE_DEVICES",
            "LD_LIBRARY_PATH",
            "VIRTUAL_ENV",
            "TRITON_CACHE_DIR",
            "TMPDIR",
            "SYSTEMROOT",
        )
        if k in os.environ
    }
    env.update(
        PYTHONPATH=str(Path(__file__).resolve().parents[2]),
        PYTHONHASHSEED="0",
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS=str(request.get("threads", 4)),
    )
    try:
        p = subprocess.run(
            [sys.executable, "-m", "quantforge.worker"],
            input=canonical(request),
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
            env=env,
            cwd=str(Path(__file__).resolve().parents[2]),
        )
    except subprocess.TimeoutExpired as exc:
        raise FailedEvaluation("Worker timeout") from exc
    if p.returncode:
        raise FailedEvaluation(p.stderr[-2400:])
    try:
        return json.loads(p.stdout)
    except ValueError as exc:
        raise FailedEvaluation("Invalid worker output") from exc


class Evaluator:
    def __init__(self, run, execute=worker):
        self.run = run
        self.execute = execute
        self.cfg = run.config
        self.s = run.state

    def request(self, model, kind, source, ref=None, context=None):
        data = {
            "kind": kind,
            "model": self.cfg[model],
            "device": self.cfg.get("device", "cuda"),
            "source": source,
            "site": (context or {}).get(
                "site",
                {
                    "layer": self.cfg.get("layer", 0),
                    "projection": self.cfg.get("projection", "q_proj"),
                },
            ),
            "prefix": (context or {}).get("prefix"),
            "arm": (context or {}).get("arm", "joint"),
            "global_measure": (context or {}).get("global_measure", False),
            "suite": "wt2" if self.cfg["mode"] == "rtn" else "fit3",
            "bf16": ref,
            "smoke_limit": self.cfg.get("smoke_limit"),
        }
        if model == "transfer":
            # A visible projection need not exist in the transfer architecture.
            data["site"] = {"layer": 0, "projection": "q_proj"}
        if kind in ("F", "G") and self.cfg.get("cache_projections", True):
            data["snapshot"] = {
                "path": str((self.run.root / ("projections-" + model)).resolve()),
                "identity": key([self.s["identity"], model]),
            }
        return self.execute(data, self.cfg.get("timeout", 7200))

    def handle(self, kind, source, parent=None, context=None):
        return execution_id(self.s["identity"], kind, source, parent, context)

    def call(self, kind, source, packet, parent=None, cost=1, context=None):
        ident = self.handle(kind, source, parent, context)
        if ident in self.s["cache"]:
            result = self.s["cache"][ident]
            if "failed" in result:
                raise FailedEvaluation(result["failed"])
            # Replay of a partially completed packet must not suppress its own gate.
            return result, any(e["packet"] == packet and e["id"] == ident for e in self.s["ledger"])
        role = "transfer" if kind in ("G", "heldout") else "visible"
        if (
            kind not in ("P", "C")
            and self.cfg["mode"] != "rtn"
            and role not in self.s.setdefault("references", {})
        ):
            try:
                ref = self.request(role, "bf16", "")
            except FailedEvaluation as exc:
                raise MissingReference(
                    "Could not prepare BF16 reference. Resume the pending packet."
                ) from exc
            require(all(x > 0 for x in ref.values()), "Nonpositive BF16 reference")
            self.s["references"][role] = ref
            self.run.commit()
        ref = self.s.get("references", {}).get(role)
        self.run.reserve(kind, ident, cost, packet)
        try:
            result = self.request(role, kind, source, ref, context)
            if "entry_failure" in result:
                if kind == "F" and cost:
                    self.s["ledger"][-1]["kind"] = "E"
                raise FailedEvaluation(result["entry_failure"] + ": " + result["reason"])
            if kind == "G":
                base = self.request(role, kind, parent, ref)
                if "entry_failure" in base:
                    raise FailedEvaluation("Transfer parent unavailable")
                # Private cache only. Search reads just the comparison bit.
                result = {
                    "passed": result["score"] < base["score"],
                    "candidate": result["score"],
                    "parent": base["score"],
                }
            canonical(result)
        except (FailedEvaluation, ValueError) as error:
            self.run.finish({"failed": str(error)}, "failed")
            raise FailedEvaluation(str(error)) from error
        self.run.finish(result)
        return result, True

    def heldout(self, number, source):
        report, _ = self.call(
            "heldout", source, "heldout-" + str(number), cost=0, context={"checkpoint": str(number)}
        )
        self.s["heldout"][str(number)] = report["score"]
        self.run.commit()
