"""Search, resume and inspect locally generated workspaces."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from .agents.accounting import session
from .agents.api import API, totals
from .evaluator import Evaluator
from .protocol import require
from .search import Search
from .workspace import Run, commit, identity, key, read, validated, workspace


def configuration(path, require_api=True):
    c = read(Path(path))
    require(c["mode"] in ("production", "comparison", "rtn"), "Unknown protocol")
    for k in ("budget", "rounds", "seed"):
        require(type(c[k]) is int and c[k] >= int(k != "seed"), "Invalid " + k)
    if "allocation" in c:
        limits = c["allocation"]
        require(
            c["mode"] == "rtn"
            and set(limits) == {"F", "C", "P"}
            and all(type(x) is int and x >= 0 for x in limits.values())
            and sum(limits.values()) == c["budget"]
            and limits["F"] <= c["rounds"]
            and limits["P"] <= limits["F"],
            "Invalid RTN allocation",
        )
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
        "Select cpu or cuda. Set gpu to a single GPU index.",
    )
    require(type(c.get("gpu", 0)) is int and c.get("gpu", 0) >= 0, "Invalid GPU index")
    # Pin the worker image rather than a mutable tag for the entire run.
    c["image"] = subprocess.check_output(
        [
            "docker",
            "image",
            "inspect",
            "--format={{.Id}}",
            c.get("image", "quantforge-worker:local"),
        ],
        text=True,
    ).strip()
    for k in ("coder", "proposer") if require_api else ():
        opts = c["api"][k]
        if opts.get("tokenizer"):
            tokenizer = Path(opts["tokenizer"]).expanduser().resolve()
            require(tokenizer.is_file(), f"Missing {k} tokenizer JSON: {tokenizer}")
            opts["tokenizer"] = str(tokenizer)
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
    """Recheck local packet hashes, control selection, gate decisions, lineage and charges."""
    from .audit import replay

    state = validated(root / "state.json")
    counts = replay(root, state)
    seconds = {}
    for row in state["ledger"]:
        observation = state["cache"][row["id"]]
        if row["cost"] and "seconds" in observation:
            seconds.setdefault(row["kind"], []).append(observation["seconds"])
    best = state["best"]
    return {
        "rounds": len(state["history"]),
        "calls": sum(counts.values()),
        "costs": counts,
        "unspent": state["budget"] - sum(counts.values()),
        "heldout_checks": len(state["heldout"]),
        "worker_seconds": seconds,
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
    evaluate.add_argument("--suite", choices=("fit3", "wt2"))
    search = cmds.add_parser("search")
    search.add_argument("--config", required=True)
    search.add_argument("--steps", type=int)
    resolve = cmds.add_parser(
        "resolve", help="Close an interrupted evaluator as failed, keeping its charge"
    )
    for c in (search, resolve, cmds.add_parser("audit"), cmds.add_parser("usage")):
        c.add_argument("--run", required=True)
    a = p.parse_args()
    if a.action == "evaluate":
        from .evaluator import worker

        cfg = configuration(a.config, require_api=False)
        suite = a.suite or ("wt2" if cfg["mode"] == "rtn" else "fit3")
        source = Path(a.program).read_text()
        compile(source, "candidate.py", "exec")
        params = {
            "model": cfg["visible"],
            "suite": suite,
            "device": cfg.get("device", "cuda"),
            "source": source,
            "image": cfg["image"],
            "gpu": cfg.get("gpu", 0),
            "smoke_limit": cfg.get("smoke_limit"),
        }
        timeout = cfg.get("timeout", 7200)
        ref = worker(dict(params, kind="bf16"), timeout) if suite != "wt2" else None
        report = worker(dict(params, kind="F", bf16=ref), timeout)
        require("entry_failure" not in report, str(report))
        print(json.dumps(dict(report, reference=ref, smoke="smoke_limit" in cfg), indent=2))
        return
    if a.action == "usage":
        require(Path(a.run).is_dir(), "Unknown workspace")
        with workspace(a.run) as root:
            print(json.dumps(totals(root), indent=2))
        return
    with workspace(a.run) as root:
        if a.action == "resolve":
            path = root / "state.json"
            s = validated(path)
            require(s["inflight"] is not None, "No interrupted call")
            entry = s["ledger"][s["inflight"]]
            if entry["cost"] == 0:
                entry["id"] = key(["infrastructure", s["inflight"], entry["id"]])
            entry["status"] = "failed"
            s["cache"][entry["id"]] = {"failed": "Interrupted evaluator"}
            entry["result_hash"] = key(s["cache"][entry["id"]])
            s["inflight"] = None
            commit(path, s)
            print("Interrupted evaluation marked failed. Resume search to finish adjudication.")
            return
        if a.action == "search":
            require(a.steps is None or a.steps > 0, "Use a positive step count")
            with session(root):
                cfg = configuration(a.config)
                run = Run(root, cfg, identity(cfg))
                best = Search(run, API(cfg["api"], root), Evaluator(run)).search(a.steps)
                (root / "best.py").write_text(best["source"])
        print(json.dumps(audit(root), indent=2))


if __name__ == "__main__":
    main()
