"""Re-run the controller offline with frozen decisions and recorded observations."""

import math
from pathlib import Path
from tempfile import TemporaryDirectory

from ..protocol import require
from .engine import Search
from .evaluator import Evaluator, FailedEvaluation
from .store import Run, canonical, key, read


class Recorded:
    offline = True

    def __init__(self, root, history):
        self.root = root
        self.history = history

    def ask(self, phase, ctx, seed):
        row = self.history[self.index]
        tag = row["packet"]
        require(len(tag) == 64 and all(x in "0123456789abcdef" for x in tag), "Bad packet name")
        packet = read(self.root / (tag + ".json"))
        require(key(packet) == tag, "Packet integrity failure")
        return {
            "choose": row["choice"],
            "plan": packet["registration"],
            "code": {
                "source": packet["source"],
                "controls": {
                    c["id"]: c["source"]
                    for c in packet["conditions"]
                    if c["kind"] == "control" and "arm" not in c
                },
            },
            "analyze": row["analysis"],
        }[phase]


class Offline(Evaluator):
    def __init__(self, run, state):
        super().__init__(run)
        self.original = state

    def call(self, kind, source, packet, parent=None, cost=1, context=None):
        ident = self.handle(kind, source, parent, context)
        if ident in self.s["cache"]:
            return super().call(kind, source, packet, parent, cost, context)
        index = len(self.s["ledger"])
        while cost == 0 and index < len(self.original["ledger"]):
            old = self.original["ledger"][index]
            if old["id"] != key(["infrastructure", index, ident]):
                break
            result = self.original["cache"][old["id"]]
            require("failed" in result, "Invalid zero-cost retry")
            self.run.reserve(kind, ident, cost, packet)
            self.run.finish(result, "failed")
            require(old == self.s["ledger"][-1], "Invalid retry charge")
            index += 1
        require(index < len(self.original["ledger"]), "Missing evaluator charge")
        item = self.original["ledger"][index]
        require(ident in self.original["cache"], "Missing observation")
        result = self.original["cache"][ident]
        require(item.get("result_hash") == key(result), "Observation changed")
        if "profile" in result:
            site = result["site"]
            require(
                result["metrics"] == result["profile"][site]
                and result["calls"] == result["invocations"][site],
                "Observation site mismatch",
            )
        if kind in ("F", "heldout") and "failed" not in result:
            values = result["values"]
            if "wikitext2" in values:
                from .scoring import fit

                role = "visible" if kind == "F" else "transfer"
                score = (
                    values["wikitext2"]
                    if self.cfg["mode"] == "rtn"
                    else fit(values, self.original["references"][role])
                )
                require(score == result["score"], "Inconsistent objective")
        if kind == "F" and item["kind"] == "E" and cost and "failed" in result:
            kind = "E"
        self.run.reserve(kind, ident, cost, packet)
        self.run.finish(result, "failed" if "failed" in result else "done")
        require(item == self.s["ledger"][-1], "Unexpected evaluator identity, charge or order")
        if "failed" in result:
            raise FailedEvaluation(result["failed"])
        if kind == "G":
            require(
                set(result) == {"passed", "candidate", "parent"}
                and type(result["passed"]) is bool
                and all(
                    type(result[k]) in (int, float) and math.isfinite(result[k])
                    for k in ("parent", "candidate")
                )
                and result["passed"] == (result["candidate"] < result["parent"]),
                "Invalid gate result",
            )
        return result, True


def replay(root, state):
    require(state["inflight"] is None, "Incomplete call")
    counts = {}
    with TemporaryDirectory() as d:
        run = Run(Path(d), state["protocol"], state["identity"])
        answers = Recorded(root, state["history"])
        search = Search(run, answers, Offline(run, state))
        search.initialize()
        for i, row in enumerate(state["history"]):
            require(i < run.config["rounds"], "Round budget exceeded")
            answers.index = i
            search.checkpoints()
            run.state["pending"]["rejected"] = row["rejected"]
            computed = search.step()
            require(
                canonical(row) == canonical(computed), "Inconsistent evidence, verdict or promotion"
            )
        search.checkpoints()
        if run.config["mode"] == "comparison" and (
            len(state["history"]) == run.config["rounds"] or run.count() == run.config["budget"]
        ):
            search.eval.heldout("final", run.state["archive"][str(run.state["best"])]["source"])
        # A resolved interruption can still have an unadjudicated suffix. Never certify it.
        require(not state["pending"], "Unadjudicated packet: resume search before audit")
        for name in (
            "mode",
            "budget",
            "smoke",
            "best",
            "archive",
            "queue",
            "heldout",
            "ledger",
            "cache",
            "retired",
        ):
            require(
                canonical(run.state.get(name)) == canonical(state.get(name)),
                "Replay mismatch in " + name,
            )
        for item in run.state["ledger"]:
            counts[item["kind"]] = counts.get(item["kind"], 0) + item["cost"]
    return counts
