"""One rolling projection snapshot per evaluator role. No candidate-provided paths."""

from pathlib import Path

import torch

from hires.checkpoint import digest

from ..protocol import require
from ..search.store import key, read, save
from .tensor import TERMINAL, signature


class Snapshot:
    def __init__(self, spec, source):
        self.root = Path(spec["path"])
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        upstream = {k: v for k, v in signature(source).items() if k not in TERMINAL}
        self.identity = key([spec["identity"], upstream])
        self.meta = self.root / "manifest.json"
        self.info = read(self.meta) if self.meta.exists() else {}
        self.hit = self.info.get("identity") == self.identity and self.info.get("complete") is True
        if not self.hit:
            self.info = {"identity": self.identity, "files": {}}
            save(self.meta, self.info)

    def put(self, i, data):
        name = f"{i}.pt"
        dest = self.root / name
        tmp = dest.with_suffix(".tmp")
        torch.save(data, tmp)
        tmp.replace(dest)
        self.info["files"][name] = digest(dest)

    def finish(self, profile, trace, sha):
        self.info.update(profile=profile, trace=trace, sha=sha, complete=True)
        save(self.meta, dict(self.info, checksum=key(self.info)))

    def get(self, i, device):
        require(
            key({k: v for k, v in self.info.items() if k != "checksum"}) == self.info["checksum"],
            "Modified projection manifest",
        )
        name = f"{i}.pt"
        path = self.root / name
        require(digest(path) == self.info["files"][name], "Modified projection snapshot")
        return torch.load(path, weights_only=True, map_location=device)
