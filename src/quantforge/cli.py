"""Search, resume and inspect locally generated workspaces."""

import argparse
import json
import os
from pathlib import Path

from .agents.api import API, totals
from .protocol import require
from .search.engine import Search
from .search.evaluator import Evaluator
from .search.store import Run, identity, key, read, save, workspace


def configuration(path, require_api=True):
    c = read(Path(path))
    require(c["mode"] in ("production", "comparison", "rtn"), "Unknown protocol")
    for k in ("budget", "rounds", "seed"):
        require(type(c[k]) is int and c[k] >= int(k != "seed"), "Invalid " + k)
    for k in ("visible", "transfer"):
        require(k in c, "Missing " + k + " model")
        for field in ("path", "cache", "tasks"):
            if field in c[k]:
                c[k][field] = str(Path(c[k][field]).expanduser().resolve())
    require(
        c["visible"]["path"] != c["transfer"]["path"], "Use separate visible and transfer models"
    )
    require(
        c.get("device", "cuda") in ("cuda", "cpu"),
        "Select cpu or cuda. Use CUDA_VISIBLE_DEVICES to select the GPU.",
    )
    require(type(c.get("layer", 0)) is int and c.get("layer", 0) >= 0, "Invalid diagnostic layer")
    require(
        c.get("projection", "q_proj")
        in {p + "_proj" for p in ("q", "k", "v", "o", "up", "gate", "down")},
        "Invalid diagnostic projection",
    )
    for k in ("coder", "proposer") if require_api else ():
        opts = c["api"][k]
        if "model_env" in opts:
            opts["model"] = os.environ.get(opts["model_env"])
        if "base_url_env" in opts:
            opts["base_url"] = os.environ.get(opts["base_url_env"], "https://api.openai.com/v1")
        require(opts.get("model"), "Set the " + k + " model or model_env")
        require(
            "api_key" not in opts and os.environ.get(opts.get("key_env", "OPENAI_API_KEY")),
            "Supply API credentials through key_env",
        )
    if "smoke_limit" in c:
        require(type(c["smoke_limit"]) is int and c["smoke_limit"] > 0, "Bad smoke limit")
    return c


def audit(root):
    """Recheck local packet hashes, Eq. 12, gate decisions, lineage and charges."""
    from .protocol import gate_trigger, retain
    from .search.controls import validate_and_select
    from .search.evaluator import execution_id

    state = read(root / "state.json")
    require(state["inflight"] is None, "Incomplete call")
    counts = {}
    ledger = state["ledger"]
    entries = {}
    for item in ledger:
        require(item["status"] in ("done", "failed"), "Unresolved call")
        expected = 0 if item["kind"] == "heldout" or item["packet"] == "baseline" else 1
        require(item["cost"] == expected, "Bad evaluator charge")
        require(
            item["id"] not in entries and item["id"] in state["cache"],
            "Missing or duplicate execution",
        )
        entries[item["id"]] = item
        counts[item["kind"]] = counts.get(item["kind"], 0) + item["cost"]
    require(sum(counts.values()) <= state["budget"], "Evaluator budget exceeded")
    best = 0
    admitted = {0}
    for round_id, row in enumerate(state["history"], 1):
        tag = row["packet"]
        p = read(root / (tag + ".json"))
        require(key(p) == tag and p["evaluator"] == state["identity"], "Changed packet")
        require(
            p["round"] == row["round"] == round_id
            and p["parent"] == row["parent"]
            and row["parent"] in admitted,
            "Lineage error",
        )
        parent = state["archive"][str(p["parent"])]
        require(key(parent["source"]) == p["parent_hash"], "Changed parent")
        require(
            [c["id"] for c in validate_and_select(p)] == p["certificate"]["conditions"],
            "Changed control selection",
        )
        require(row["previous"] == best, "Wrong incumbent")
        passed = False
        promoted = False
        gate = None
        if row["verdict"] != "UNSAFE":
            ident = execution_id(state["identity"], "F", p["source"])
            measured = state["cache"][ident]
            fresh = entries[ident]["packet"] == tag
            score = measured["score"]
            previous_score = parent["result"]["score"]
            if gate_trigger(state["mode"], fresh, score, previous_score):
                result = state["cache"][
                    execution_id(state["identity"], "G", p["source"], parent["source"])
                ]
                gate = result.get("passed", "unavailable")
            allowed = state["mode"] != "production" or (fresh and gate is True)
            passed, promoted = retain(
                score, previous_score, state["archive"][str(best)]["result"]["score"], allowed
            )
            if passed:
                require(
                    state["archive"][str(round_id)] == {"source": p["source"], "result": measured},
                    "Archive mismatch",
                )
                admitted.add(round_id)
            if promoted:
                best = round_id
        require(
            (passed, promoted, gate, best)
            == (row["accepted"], row["promoted"], row["gate"], row["best"]),
            "Inconsistent gate or promotion",
        )
    require(best == state["best"], "Best program mismatch")
    return {
        "rounds": len(state["history"]),
        "calls": sum(counts.values()),
        "costs": counts,
        "best": best,
        "smoke": state["smoke"],
        "usage": totals(root),
    }


def main():
    p = argparse.ArgumentParser()
    cmds = p.add_subparsers(dest="action", required=True)
    evaluate = cmds.add_parser(
        "evaluate", help="Independently rebuild and score an exported program"
    )
    evaluate.add_argument("--program", required=True)
    evaluate.add_argument("--config", required=True)
    evaluate.add_argument("--suite", choices=("fit3", "fit7", "wt2"), default="fit3")
    search = cmds.add_parser("search")
    search.add_argument("--config", required=True)
    search.add_argument("--steps", type=int)
    resolve = cmds.add_parser(
        "resolve", help="Close an interrupted evaluator as failed, keeping its charge"
    )
    for c in (search, resolve, cmds.add_parser("audit")):
        c.add_argument("--run", required=True)
    a = p.parse_args()
    if a.action == "evaluate":
        from .programs.tensor import parse
        from .search.evaluator import worker

        cfg = configuration(a.config, require_api=False)
        source = Path(a.program).read_text()
        parse(source)
        params = {
            "model": cfg["visible"],
            "suite": a.suite,
            "device": cfg.get("device", "cuda"),
            "source": source,
            "projection": cfg.get("projection", "q_proj"),
            "layer": cfg.get("layer", 0),
            "smoke_limit": cfg.get("smoke_limit"),
        }
        timeout = cfg.get("timeout", 7200)
        ref = worker(dict(params, kind="bf16"), timeout) if a.suite != "wt2" else None
        report = worker(dict(params, kind="F", bf16=ref), timeout)
        require("entry_failure" not in report, str(report))
        print(json.dumps(dict(report, reference=ref, smoke="smoke_limit" in cfg), indent=2))
        return
    with workspace(a.run) as root:
        if a.action == "resolve":
            path = root / "state.json"
            s = read(path)
            require(s["inflight"] is not None, "No interrupted call")
            entry = s["ledger"][s["inflight"]]
            entry["status"] = "failed"
            s["cache"][entry["id"]] = {"failed": "Interrupted evaluator"}
            s["inflight"] = None
            save(path, s)
        if a.action == "search":
            require(a.steps is None or a.steps > 0, "Use a positive step count")
            cfg = configuration(a.config)
            run = Run(root, cfg, identity(cfg))
            best = Search(run, API(cfg["api"], root), Evaluator(run)).search(a.steps)
            (root / "best.py").write_text(best["source"])
        print(json.dumps(audit(root), indent=2))


if __name__ == "__main__":
    main()
