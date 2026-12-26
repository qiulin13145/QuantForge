"""Two frontiers, API research decisions and deterministic protocol enforcement."""

from ..programs.tensor import baseline, signature
from ..protocol import RESPONSES, ContractError, gate_trigger, require, retain
from .contracts import analysis, compile_packet, evidence, plan, text
from .evaluator import FailedEvaluation
from .store import key


def question(s, parent, description, priority, scope=None, response=None, controls=()):
    entry = {
        "id": len(s["queue"]),
        "parent": parent,
        "question": description,
        "priority": priority,
        "scope": scope,
        "response": response,
        "status": "open",
        "used_controls": list(controls),
    }
    s["queue"].append(entry)


def queue(s, mode):
    eligible = [
        x
        for x in s["queue"]
        if x["status"] == "open" and (mode != "rtn" or x["parent"] == s["best"])
    ]
    return sorted(eligible, key=lambda x: (-x["priority"], x["id"]))


def public(residual):
    return {k: v for k, v in residual.items() if k != "used_controls"}


class Search:
    def __init__(self, run, api, evaluator):
        self.run = run
        self.api = api
        self.eval = evaluator
        self.s = run.state
        self.cfg = run.config
        self.mode = self.cfg["mode"]

    def ask(self, phase, ctx, validate):
        p = self.s["pending"]
        if phase in p:
            return p[phase]
        seed = (
            self.cfg["seed"]
            + len(self.s["history"]) * 16
            + ["choose", "plan", "code", "analyze"].index(phase) * 4
        )
        feedback = {}
        for attempt in range(3):
            obj = self.api.ask(phase, dict(ctx, **feedback), seed + attempt)
            try:
                response = validate(obj)
            except (
                ValueError,
                KeyError,
                TypeError,
                IndexError,
                AttributeError,
                OverflowError,
                RecursionError,
            ) as exc:
                feedback = {"correction": str(exc)[:500], "previous": obj}
                p.setdefault("rejected", []).append(dict(phase=phase, **feedback))
                self.run.commit()
                continue
            p[phase] = response
            self.run.commit()
            return response
        raise ContractError(
            "Three invalid " + phase + " replies. Inspect pending.rejected, then resume."
        )

    def initialize(self):
        if not self.s["archive"]:
            source = baseline("rtn" if self.mode == "rtn" else "gptq")
            result, _ = self.eval.call("F", source, "baseline", cost=0)
            self.s["archive"]["0"] = {"source": source, "result": result}
            question(
                self.s,
                0,
                "Identify a falsifiable cause of projection reconstruction error.",
                2,
                "reconstruct",
            )
            question(
                self.s, 0, "Which coordinates amplify strict activation error?", 1, "transform"
            )
            self.run.commit()

    def packet(self):
        s = self.s
        q = queue(s, self.mode)
        require(q, "No open residual")

        def choose(a):
            require(
                type(a["residual"]) is int
                and any(x["id"] == a["residual"] for x in q)
                and text(a["reason"]),
                "Choose an open residual with rationale",
            )
            return a

        scores = {k: v["result"]["score"] for k, v in s["archive"].items()}
        prior = [
            {k: r[k] for k in ("round", "parent", "verdict", "gate", "promoted", "analysis")}
            for r in s["history"][-8:]
        ]
        choice = self.ask(
            "choose",
            {"queue": list(map(public, q)), "scores": scores, "best": s["best"], "recent": prior},
            choose,
        )
        residual = s["queue"][choice["residual"]]
        parent = s["archive"][str(residual["parent"])]
        ctx = {
            "residual": public(residual),
            "parent_source": parent["source"],
            "parent_result": parent["result"],
            "remaining": self.cfg["budget"] - self.run.count(),
            "recent": prior,
            "objective": "wt2" if self.mode == "rtn" else "fit3",
        }

        def check(p):
            plan(p, residual)
            need = (
                1
                + len(p["selected"])
                + int(p["probe"]["separate"])
                + int(self.mode == "production")
            )
            require(
                need <= ctx["remaining"],
                "Reserve one call each for primary, controls, separate probe and any production gate",
            )
            return p

        proposal = self.ask("plan", ctx, check)

        def check_code(a):
            packet = compile_packet(proposal, a, parent["source"], residual)
            candidate = key(signature(packet["source"]))
            require(
                candidate not in s.get("retired", {}).get(str(residual["parent"]), []),
                "Intervention already retired for this parent. Implement a distinct change.",
            )
            return packet

        code = self.ask(
            "code", {"parent_source": parent["source"], "proposal": proposal}, check_code
        )
        frozen = dict(
            **code,
            parent=residual["parent"],
            residual=residual["id"],
            evaluator=s["identity"],
            parent_hash=key(parent["source"]),
            requirement=public(residual),
            round=len(s["history"]) + 1,
        )
        return frozen, self.run.freeze(frozen), parent, residual

    def step(self):
        s = self.s
        pending = s["pending"]
        if "packet" in pending:
            tag = pending["packet"]
            packet = self.run.load(tag)
            parent = s["archive"][str(packet["parent"])]
            r = s["queue"][packet["residual"]]
            require(
                packet["parent_hash"] == key(parent["source"])
                and packet["requirement"] == public(r),
                "Parent or requirement changed during execution",
            )
        else:
            packet, tag, parent, r = self.packet()
            pending["packet"] = tag
            self.run.commit()
        source = packet["source"]
        names = packet["certificate"]["conditions"]
        by_id = {c["id"]: c for c in packet["conditions"]}
        observations = {}
        primary = None
        gate = None
        fresh = False
        try:
            for index, name in enumerate(names):
                result, is_new = self.eval.call(
                    "F" if index == 0 else "C", by_id[name]["source"], tag
                )
                observations[name] = result
                if index == 0:
                    primary, fresh = result, is_new
            probe = self.eval.call("P", source, tag)[0] if packet["probe"]["separate"] else primary
            ev = evidence(packet, observations, parent["result"], probe)
        except FailedEvaluation:
            ev = {
                "probe_pass": False,
                "allowed": ["UNSAFE"],
                "failure": "Execution or operand check failed",
            }
        # Persist scientific reasoning before calling the hidden evaluator.
        a = self.ask(
            "analyze",
            dict(
                proposal=pending["plan"],
                parent_result=parent["result"],
                observations=observations,
                **ev,
            ),
            lambda obj: analysis(obj, ev["allowed"]),
        )
        verdict = a["verdict"]
        accepted = promoted = False
        if verdict in ("NO_EFFECT", "UNSAFE"):
            retired = s.setdefault("retired", {}).setdefault(str(r["parent"]), [])
            retired.append(key(signature(source)))
        if verdict != "UNSAFE":
            score = primary["score"]
            base = parent["result"]["score"]
            if gate_trigger(self.mode, fresh, score, base):
                try:
                    gate = self.eval.call("G", source, tag, parent["source"])[0]["passed"]
                except FailedEvaluation:
                    # Fail closed. Do not reinterpret execution failure as a measured comparison.
                    gate = "unavailable"
            # Reuse can never qualify a previously rejected branch through another parent.
            eligible = self.mode != "production" or (fresh and gate is True)
            accepted, promoted = retain(
                score, base, s["archive"][str(s["best"])]["result"]["score"], eligible
            )
        rid = packet["round"]
        previous = s["best"]
        if accepted:
            s["archive"][str(rid)] = {"source": source, "result": primary}
            if promoted:
                s["best"] = rid
        r["status"] = "resolved" if verdict == "SUPPORTED" else "superseded"
        if self.mode == "rtn" and promoted:
            for item in queue(s, "production"):
                if item["parent"] != rid:
                    item["status"] = "archived"
        next_parent = rid if accepted else r["parent"]
        question(
            s,
            next_parent,
            a["next"],
            a["priority"],
            a["scope"],
            RESPONSES[verdict],
            [by_id[name]["source"] for name in names[1:]],
        )
        if accepted:
            question(
                s,
                rid,
                "Remeasure the largest remaining activation or weight error and propose a distinct change.",
                1,
            )
        row = {
            "round": rid,
            "packet": tag,
            "parent": r["parent"],
            "choice": pending["choose"],
            "verdict": verdict,
            "evidence": ev,
            "gate": gate,
            "promoted": promoted,
            "accepted": accepted,
            "analysis": a,
            "previous": previous,
            "best": s["best"],
            "calls": self.run.count(),
            "rejected": pending.get("rejected", []),
        }
        s["history"].append(row)
        s["pending"] = {}
        self.run.commit()
        return row

    def search(self, steps=None):
        s = self.s
        require(s["inflight"] is None, "Interrupted evaluator. Resolve it before resuming.")
        self.initialize()
        for _ in range(self.cfg["rounds"] if steps is None else steps):
            self.checkpoints()
            if len(s["history"]) >= self.cfg["rounds"]:
                break
            if not s["pending"] and self.cfg["budget"] - self.run.count() < 1 + int(
                self.mode == "production"
            ):
                break
            row = self.step()
            print(
                f"Round {row['round']} / {row['verdict']} / {row['calls']} calls / best {row['best']}",
                flush=True,
            )
        self.checkpoints()
        if self.mode == "comparison" and (
            len(s["history"]) >= self.cfg["rounds"] or self.run.count() == self.cfg["budget"]
        ):
            self.eval.heldout("final", s["archive"][str(s["best"])]["source"])
        return s["archive"][str(s["best"])]

    def checkpoints(self):
        if self.mode != "rtn":
            return
        # Use the last completely adjudicated champion as of each exact boundary.
        for n in range(20, self.run.count() + 1, 20):
            if str(n) not in self.s["heldout"]:
                best = 0
                for row in self.s["history"]:
                    if row["calls"] <= n:
                        best = row["best"]
                self.eval.heldout(n, self.s["archive"][str(best)]["source"])
