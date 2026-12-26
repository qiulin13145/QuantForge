"""Search over two frontiers: executable parents and unresolved questions."""

from pathlib import Path

from .evaluator import FailedEvaluation
from .protocol import (
    RESPONSES,
    ContractError,
    check_rule,
    evidence,
    implement,
    require,
    validate_plan,
)
from .workspace import key


class Search:
    def __init__(self, run, api, evaluator):
        self.run, self.api, self.eval = run, api, evaluator
        self.s, self.cfg = run.state, run.config
        self.production = self.cfg["mode"] == "production"

    def initialize(self):
        if self.s["archive"]:
            return
        name = "rtn" if self.cfg["mode"] == "rtn" else "gptq"
        source = (Path(__file__).parent / "seed" / (name + ".py")).read_text()
        result, _ = self.eval.call("F", source, "baseline", cost=0)
        self.s["archive"]["0"] = {"source": source, "result": result, "eligible": True}
        self.run.commit()

    def ask(self, phase, context, check):
        """Only validated responses survive a restart."""
        pending = self.s["pending"]
        if phase in pending:
            return pending[phase]
        for _ in range(3):
            seed = int(
                key([self.cfg["seed"], len(self.s["history"]), phase, pending.get("retries", 0)])[
                    :7
                ],
                16,
            )
            answer = self.api.ask(phase, context, seed)
            try:
                check(answer)
            except (ValueError, TypeError, KeyError, AttributeError, SyntaxError, IndexError) as e:
                context = dict(context, correction=str(e)[:400])
                pending["retries"] = pending.get("retries", 0) + 1
                if phase == "code":
                    pending["implementation_feedback"] = str(e)[:400]
                self.run.commit()
                continue
            pending[phase] = answer
            self.run.commit()
            return answer
        if phase != "analyze":
            for name in ("choose", "plan", "code"):
                pending.pop(name, None)
            self.run.commit()
        raise ContractError(f"Invalid {phase} responses. Resume to retry. {context['correction']}")

    def available(self, revisit, question=None, plan=None):
        q = question or {}
        rule = (plan or q).get("probe") or {}
        controls = (
            len(plan["selected"]) if plan else int(q.get("response") == RESPONSES["UNRESOLVED"])
        )
        probe_only = bool(plan and plan.get("probe_only"))
        if revisit and plan is None and self.run.remaining().get("C") == 0:
            return bool(self.run.remaining().get("P") and self.run.count() < self.cfg["budget"])
        cost = {
            "F": int(not revisit),
            "C": controls + int(revisit and not probe_only),
            "P": int(rule.get("separate", False)),
        }
        reserve = int(self.production and not revisit)
        return self.run.count() + sum(cost.values()) + reserve <= self.cfg["budget"] and all(
            cost[k] <= n for k, n in self.run.remaining().items()
        )

    def register(self):
        s = self.s
        if "packet" in s["pending"]:
            tag = s["pending"]["packet"]
            return self.run.load(tag), tag
        archive = s["archive"]
        queue = {i: q for i, q in s["queue"].items() if self.available(False, q)}
        left = self.cfg["budget"] - self.run.count()
        menu = [
            {"id": int(k), "score": v["result"]["score"], "eligible": v["eligible"]}
            for k, v in archive.items()
        ]

        def choose(a):
            parent = str(a["parent"])
            require(
                archive[parent]["eligible"] and a["reason"].strip(), "Select an eligible parent"
            )
            reuse = a.get("revisit")
            link = a.get("residual")
            require(reuse is None or str(reuse) in archive, "Select a scored program")
            if link is not None:
                require(
                    str(link) in queue and reuse is None,
                    "Choose an open residual for a new candidate",
                )
            require(self.available(reuse is not None), "Insufficient budget for the chosen action")

        choice = self.ask(
            "choose",
            {
                "programs": menu,
                "queue": sorted(queue.values(), key=lambda q: -q["priority"]),
                "remaining": left,
                "allocation_left": self.run.remaining(),
                "fresh_allowed": self.available(False),
                "revisit_allowed": self.available(True),
                "recent": s["history"][-3:],
            },
            choose,
        )
        parent = str(choice["parent"])
        reuse = choice.get("revisit")
        question = queue.get(str(choice.get("residual")), {})
        base = archive[parent]
        source = base["source"] if reuse is None else archive[str(reuse)]["source"]
        ctx = {
            "choice": choice,
            "parent_source": base["source"],
            "parent_values": base["result"],
            "residual": question,
            "objective": "wt2" if self.cfg["mode"] == "rtn" else "fit3",
            "remaining": left,
            "gate_reserve": int(self.production and reuse is None),
            "allocation_left": self.run.remaining(),
            "recent": s["history"][-4:],
        }
        if reuse is not None:
            ctx["revisited"] = archive[str(reuse)]
        if "implementation_feedback" in s["pending"]:
            ctx["correction"] = s["pending"]["implementation_feedback"]

        def validate(plan):
            validate_plan(plan, question, reuse is not None)
            require(self.available(reuse is not None, plan=plan), "Plan exceeds budget")

        plan = self.ask("plan", ctx, validate)

        def prepare(edits):
            require("error" not in edits, edits.get("error", ""))
            programs = implement(source, edits, plan, reuse is not None)
            if reuse is None:
                for i, old in archive.items():
                    require(
                        programs["main"] != old["source"],
                        f"Existing program {i}. Choose revisit for a new experiment.",
                    )
            return programs

        code = {"parent_source": base["source"], "proposal": plan, "revisit": reuse}
        if reuse is not None:
            code["source"] = source
        edits = self.ask("code", code, prepare)
        packet = {
            "round": len(s["history"]) + 1,
            "parent": parent,
            "choice": choice,
            "question": question,
            "plan": plan,
            "edits": edits,
            "programs": prepare(edits),
            "evaluator": s["identity"],
        }
        tag = self.run.freeze(packet)
        s["pending"]["packet"] = tag
        self.run.commit()
        return packet, tag

    def measure(self, packet, tag):
        plan = packet["plan"]
        programs = packet["programs"]
        reuse = packet["choice"].get("revisit")
        local = {
            "plan": plan,
            "site": plan.get("site"),
            "experiment": packet["edits"].get("experiment", ""),
            "probe": (plan.get("probe") or {}).get("separate", False)
            and not plan.get("probe_only", False),
            "parent": self.s["archive"][packet["parent"]]["source"],
            "controls": {k: programs[k] for k in plan["selected"]},
        }
        try:
            result, _ = self.eval.call(
                "F" if reuse is None else ("P" if plan.get("probe_only") else "C"),
                programs["main"],
                tag,
                context=local,
            )
        except FailedEvaluation as exc:
            return {"failed": str(exc)}
        if reuse is not None:
            result = {**self.s["archive"][str(reuse)]["result"], **result}
        return result

    def step(self):
        packet, tag = self.register()
        s = self.s
        archive = s["archive"]
        parent = packet["parent"]
        base = archive[parent]
        result = self.measure(packet, tag)
        verdict, observed = evidence(
            packet["plan"],
            base["result"],
            result,
            revisit=packet["choice"].get("revisit") is not None,
        )

        def successors(answer):
            questions = answer.get("next") or []
            return questions if isinstance(questions, list) else [questions]

        def check(a):
            require(
                a["verdict"] == verdict and a["reason"].strip(),
                f"Reconcile with the registered signature: {verdict}",
            )
            for q in successors(a):
                require(
                    q["priority"] in range(4)
                    and q["question"].strip()
                    and q["change"].strip()
                    and type(q["probe"]["separate"]) is bool,
                    "Register a question, change and execution check",
                )
                check_rule(q["probe"])

        analysis = self.ask(
            "analyze",
            {
                "proposal": packet["plan"],
                "parent": base["result"],
                "observations": result,
                "evidence": observed,
                "allocation_left": self.run.remaining(),
            },
            check,
        )
        fresh = packet["choice"].get("revisit") is None
        new_score = fresh and "score" in result and "entry_failure" not in result
        gain = new_score and result["score"] < base["result"]["score"]
        gate = None
        if gain and self.production:
            try:
                gate = self.eval.call("G", packet["programs"]["main"], tag, base["source"])[0][
                    "passed"
                ]
            except FailedEvaluation:
                gate = "unavailable"
        accepted = gain and verdict != "UNSAFE" and (not self.production or gate is True)
        number = packet["round"]
        if new_score:
            score = {k: result[k] for k in ("values", "score", "behavior")}
            archive[str(number)] = {
                "source": packet["programs"]["main"],
                "result": score,
                "eligible": accepted,
            }
        if accepted:
            if result["score"] < archive[str(s["best"])]["result"]["score"]:
                s["best"] = number
            if self.cfg["mode"] == "rtn":
                archive[parent]["eligible"] = False
                s["queue"].clear()
        s["queue"].pop(str(packet["choice"].get("residual")), None)
        for i, q in enumerate(successors(analysis)):
            ident = f"{number}.{i}"
            s["queue"][ident] = dict(
                q,
                id=ident,
                origin=number,
                parent=str(number) if accepted else parent,
                response=RESPONSES[verdict],
            )
        row = {
            "round": number,
            "packet": tag,
            "parent": parent,
            "revisit": packet["choice"].get("revisit"),
            "verdict": verdict,
            "analysis": analysis,
            "evidence": observed,
            "gate": gate,
            "accepted": accepted,
            "best": s["best"],
            "calls": self.run.count(),
        }
        s["history"].append(row)
        s["pending"] = {}
        self.run.commit()
        return row

    def finished(self):
        return not self.s["pending"] and (
            len(self.s["history"]) >= self.cfg["rounds"]
            or not (self.available(False) or self.available(True))
        )

    def search(self, steps=None):
        s = self.s
        require(s["inflight"] is None, "Resolve the interrupted evaluation before resuming")
        self.initialize()
        for _ in range(steps or self.cfg["rounds"]):
            self.checkpoints()
            if self.finished():
                break
            row = self.step()
            print(
                f"Round {row['round']} / {row['verdict']} / {row['calls']} calls / best {row['best']}",
                flush=True,
            )
        self.checkpoints()
        best = s["archive"][str(s["best"])]
        if self.cfg["mode"] == "comparison" and self.finished():
            self.eval.heldout("final", best["source"])
        return best

    def checkpoints(self):
        if self.cfg["mode"] == "rtn":
            for n in range(20, self.run.count() + 1, 20):
                if str(n) not in self.s["heldout"]:
                    best = next(
                        (r["best"] for r in reversed(self.s["history"]) if r["calls"] <= n), 0
                    )
                    self.eval.heldout(n, self.s["archive"][str(best)]["source"])
