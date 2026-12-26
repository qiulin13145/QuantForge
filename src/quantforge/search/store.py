"""Atomic, single-writer runs. Results and usage stay in the caller's private workspace."""

import fcntl
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path

from ..protocol import require


def canonical(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))


def key(obj):
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        f.write(canonical(obj))
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def identity(config):
    """Bind a run to code, exact local inputs and protocol. Ignore unrelated cache files."""
    import importlib.metadata as md

    import _mxcore
    import quantforge
    from _mxcore.data import C4, CALIBRATION, WIKI
    from _mxcore.io import digest

    files = {}
    for role in ("proposer", "coder"):
        tokenizer = config.get("api", {}).get(role, {}).get("tokenizer")
        if tokenizer:
            files[role + "_tokenizer"] = digest(Path(tokenizer))
    for module in (_mxcore, quantforge):
        root = Path(module.__file__).parent
        for f in sorted(root.rglob("*.py")):
            files[module.__name__ + "/" + str(f.relative_to(root))] = digest(f)
    for name in ["torch", "transformers", "safetensors"]:
        files[name] = md.version(name)
    for role in ("visible", "transfer"):
        if role not in config:
            continue
        cfg = config[role]
        path = Path(cfg["path"])
        require(path.is_dir(), "Supply a local model directory")
        for f in sorted(path.iterdir()):
            if f.is_file() and f.suffix in (
                ".json",
                ".safetensors",
                ".bin",
                ".model",
                ".txt",
                ".tiktoken",
            ):
                files[str(f.resolve())] = digest(f)
        data = [Path(cfg["cache"]) / CALIBRATION, Path(cfg["cache"]) / WIKI]
        if config["mode"] != "rtn":
            data.extend(
                [Path(cfg["cache"]) / C4, Path(cfg["tasks"]) / "arc_challenge/validation.parquet"]
            )
        for f in data:
            files[str(f.resolve())] = digest(f)
    return key({"config": config, "files": files})


@contextmanager
def workspace(folder):
    root = Path(folder)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield root


def validated(path):
    data = read(path)
    require(data.pop("checksum", None) == key(data), "Run state checksum mismatch")
    return data


def commit(path, data):
    save(path, dict(data, checksum=key(data)))


class Run:
    def __init__(self, root, config, identity):
        self.root = root
        self.path = root / "state.json"
        self.config = config
        if self.path.exists():
            self.state = validated(self.path)
            require(
                self.state["identity"] == identity,
                "Evaluator, configuration or inputs changed. Use a fresh directory.",
            )
        else:
            self.state = {
                "identity": identity,
                "protocol": {
                    k: config[k]
                    for k in (
                        "mode",
                        "budget",
                        "seed",
                        "rounds",
                        "smoke_limit",
                    )
                    if k in config
                },
                "mode": config["mode"],
                "budget": config["budget"],
                "smoke": "smoke_limit" in config,
                "archive": {},
                "best": 0,
                "queue": [],
                "history": [],
                "ledger": [],
                "cache": {},
                "pending": {},
                "heldout": {},
                "inflight": None,
            }
            self.commit()

    def commit(self):
        commit(self.path, self.state)

    def freeze(self, packet):
        path = self.root / (key(packet) + ".json")
        if not path.exists():
            save(path, packet)
        require(key(read(path)) == path.stem, "Packet integrity failure")
        return path.stem

    def load(self, tag):
        packet = read(self.root / (tag + ".json"))
        require(key(packet) == tag, "Packet integrity failure")
        return packet

    def count(self):
        return sum(x["cost"] for x in self.state["ledger"])

    def reserve(self, kind, ident, cost, packet):
        require(self.state["inflight"] is None, "An interrupted call requires explicit resolution")
        require(self.count() + cost <= self.config["budget"], "Budget exhausted")
        item = {"kind": kind, "id": ident, "cost": cost, "packet": packet, "status": "running"}
        self.state["ledger"].append(item)
        self.state["inflight"] = len(self.state["ledger"]) - 1
        self.commit()

    def finish(self, result, status="done"):
        index = self.state["inflight"]
        entry = self.state["ledger"][index]
        if status == "failed" and entry["cost"] == 0:
            entry["id"] = key(["infrastructure", index, entry["id"]])
        entry.update(status=status, result_hash=key(result))
        self.state["cache"][entry["id"]] = result
        self.state["inflight"] = None
        self.commit()
