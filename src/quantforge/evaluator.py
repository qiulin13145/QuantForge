"""One disposable, network-disabled Python worker per measurement."""

import json
import subprocess
from pathlib import Path
from uuid import uuid4

import _mxcore

from .protocol import require, upstream
from .workspace import canonical, key

# Stage only these files on the container's temporary filesystem. Never mount the checkout.
START = """
import json, pathlib, runpy, sys
for path, text in json.loads(sys.stdin.readline()).items():
    p = pathlib.Path(path)
    p.parent.mkdir(exist_ok=True)
    p.write_text(text)
runpy.run_path("worker.py", run_name="__main__")
"""


class FailedEvaluation(RuntimeError):
    pass


def worker(request, timeout):
    root = Path(__file__).parent
    files = {
        f.name: f.read_text()
        for f in [root / "worker.py", root / "scoring.py", root / "protocol.py"]
    }
    for f in Path(_mxcore.__file__).parent.glob("*.py"):
        files["_mxcore/" + f.name] = f.read_text()
    request = dict(request)
    files["candidate.py"] = request.pop("source")
    container_name = "qf-" + uuid4().hex
    cmd = [
        "docker",
        "run",
        "--rm",
        "-i",
        "--name",
        container_name,
        "--pull=never",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--pids-limit=256",
        "--user=65534:65534",
        "--tmpfs=/tmp:rw,mode=1777",
        "-w",
        "/tmp",
        "-e",
        "HOME=/tmp",
        "-e",
        "HF_HUB_OFFLINE=1",
        "-e",
        "OPENBLAS_NUM_THREADS=1",
    ]
    if request["device"] == "cuda":
        cmd += ["--gpus", "device=" + str(request.pop("gpu", 0))]
    artifacts = {}
    for name, (path, readonly) in request.pop("mounts", {}).items():
        target = "/frozen-" + name
        cmd += ["--mount", f"type=bind,src={path},dst={target}" + (",readonly" if readonly else "")]
        artifacts[name] = target
    request["artifacts"] = artifacts
    model = {}
    for field in ("path", "cache", "tasks"):
        if field in request["model"]:
            model[field] = "/inputs/" + field
            cmd += [
                "--mount",
                f"type=bind,src={request['model'][field]},dst={model[field]},readonly",
            ]
    request["model"] = model
    cmd += ["--entrypoint", "python", request.pop("image", "quantforge-worker:local"), "-c", START]
    try:
        p = subprocess.run(
            cmd,
            input=canonical(files) + "\n" + canonical(request),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as e:
        subprocess.run(["docker", "rm", "-f", container_name], capture_output=True, check=False)
        raise FailedEvaluation("Evaluation timed out") from e
    if p.returncode:
        raise FailedEvaluation(p.stderr[-1000:])
    try:
        return json.loads(p.stdout)
    except ValueError as e:
        raise FailedEvaluation("Invalid worker response") from e


class Evaluator:
    def __init__(self, run):
        self.run = run
        self.cfg = run.config
        self.s = run.state

    def request(self, role, kind, source, ref=None, local=None):
        mounts = {}
        if local:
            for code in (source, local["parent"], *local["controls"].values()):
                name = upstream(code)
                path = self.run.root.resolve() / "projections" / name
                if (path / "ready").is_file():
                    mounts[name] = (str(path), True)
                elif code == source and local["plan"].get("freeze") and kind == "F":
                    path.parent.mkdir(exist_ok=True, mode=0o700)
                    path.mkdir(exist_ok=True)
                    # Only this empty artifact directory is writable by the container UID.
                    path.chmod(0o777)
                    mounts[name] = (str(path), False)
        return worker(
            {
                "mounts": mounts,
                "kind": kind,
                "source": source,
                "local": local,
                "model": self.cfg[role],
                "bf16": ref,
                "suite": "wt2" if self.cfg["mode"] == "rtn" else "fit3",
                "device": self.cfg.get("device", "cuda"),
                "gpu": self.cfg.get("gpu", 0),
                "image": self.cfg["image"],
                "smoke_limit": self.cfg.get("smoke_limit"),
            },
            self.cfg.get("timeout", 7200),
        )

    def handle(self, kind, source, parent=None, context=None):
        # Primary scores are unique by program. Local observations are scoped to that packet.
        return key([self.s["identity"], kind, source, parent, context])

    def call(self, kind, source, packet, parent=None, cost=1, context=None):
        ident = self.handle(kind, source, parent, context)
        if ident in self.s["cache"]:
            result = self.s["cache"][ident]
            if "failed" in result:
                raise FailedEvaluation(result["failed"])
            # Replay of a partially completed packet must not suppress its own gate.
            return result, any(e["packet"] == packet and e["id"] == ident for e in self.s["ledger"])
        role = "transfer" if kind in ("G", "heldout") else "visible"
        if self.cfg["mode"] != "rtn" and role not in self.s.setdefault("references", {}):
            try:
                ref = self.request(role, "bf16", "")
            except FailedEvaluation as error:
                # No call was reserved. Retain the packet and retry setup on resume.
                raise RuntimeError(f"Unable to load {role} BF16 reference") from error
            require(all(x > 0 for x in ref.values()), "Nonpositive BF16 reference")
            self.s["references"][role] = ref
            self.run.commit()
        ref = self.s.get("references", {}).get(role)
        local = context if kind in ("F", "C", "P") else None
        self.run.reserve(kind, ident, cost, packet, local)
        try:
            result = self.request(role, kind, source, ref, local)
            if "entry_failure" in result and kind == "F" and cost:
                self.s["ledger"][-1]["kind"] = "E"
            if kind == "G":
                base = self.request(role, kind, parent, ref)
                # Private cache only. Search reads just the comparison bit.
                result = {
                    "passed": result["score"] < base["score"],
                    "candidate": result["score"],
                    "parent": base["score"],
                }
            canonical(result)
            if local:
                self.run.check_local(result, local)
        except (FailedEvaluation, ValueError, KeyError, TypeError) as error:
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
