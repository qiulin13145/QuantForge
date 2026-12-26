"""Two frontiers, API research decisions and deterministic protocol enforcement."""

from ..agents.context import bounded
from ..programs.tensor import LAYER, baseline, parse, signature
from ..protocol import RESPONSES, ContractError, gate_trigger, require, retain
from .contracts import analysis, apply_edit, compile_packet, evidence, plan, preview, text
from .evaluator import FailedEvaluation
from .store import canonical, key


def question(
    s,
    parent,
    description,
    priority,
    scope=None,
    response=None,
    controls=(),
    origin=None,
    required=None,
):
    entry = {
        "id": len(s["queue"]),
        "parent": parent,
        "question": description,
        "priority": priority,
        "scope": scope,
        "response": response,
        "status": "open",
        "origin": origin,
        "required": required,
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


def at(result, site):
    if "profile" not in result:
        return result
    name = f"{site['layer']}.{site['projection']}"
    require(name in result["profile"], "Site absent from measured profile")
    return {
        **result,
        "site": name,
        "metrics": result["profile"][name],
        "calls": result["invocations"][name],
    }


def brief(result):
    return {k: v for k, v in result.items() if k not in ("profile", "invocations")}


def hotspots(result):
    profiles = result.get("profile", {})
    return sorted(profiles.items(), key=lambda kv: (-kv[1]["mse"], kv[0]))[:4]


def diagnostic(p, c=None):
    scope = c["scope"] if c else p["scope"]
    metric = p["metric"] if c else p["probe"]["metric"]
    ctx = {
        "site": p["site"],
        "global_measure": metric == "kl" or scope in LAYER,
    }
    if c is not None:
        ctx.update(prefix=p["source"], arm=c.get("arm", "joint"))
    return ctx


def reopen(s, parent):
    measured = hotspots(s["archive"][str(parent)]["result"])
    question(
        s, parent, "Identify a distinct cause of the measured residuals: " + canonical(measured), 1
    )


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
        seed = int(
            key([self.cfg["seed"], len(self.s["history"]), phase, len(p.get("rejected", []))])[:7],
            16,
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
        if phase in ("code", "plan"):
            for keyname in ("choose", "plan", "code"):
                p.pop(keyname, None)
            self.run.commit()
        raise ContractError(
            "Three invalid " + phase + " replies. Inspect pending.rejected, then resume."
        )

    def initialize(self):
        if not self.s["archive"]:
            source = baseline("rtn" if self.mode == "rtn" else "gptq")
            result, _ = self.eval.call("F", source, "baseline", cost=0)
            self.s["archive"]["0"] = {"source": source, "result": result}
            question(self.s, 0, "Which measurable error should be investigated first, and why?", 1)
            self.run.commit()

    def packet(self):
        s = self.s
        for k in sorted(s["archive"], key=int):
            if self.mode == "rtn" and int(k) != s["best"]:
                continue
            if not any(x["status"] == "open" and x["parent"] == int(k) for x in s["queue"]):
                reopen(s, int(k))
        q = queue(s, self.mode)
        remaining = self.cfg["budget"] - self.run.count()
        minimum = 1 + int(self.mode == "production")
        q = [
            x
            for x in q
            if remaining
            >= minimum + int(bool(x["required"])) + int(x["response"] == "ADD_DISCRIMINATOR")
        ]
        if not q:
            reopen(s, s["best"])
            q = [s["queue"][-1]]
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
            "mode": self.mode,
            "minimum_reserve": 1 + int(self.mode == "production"),
            "residual": public(residual),
            "parent_source": parent["source"],
            "parent_result": brief(parent["result"]),
            "largest": hotspots(parent["result"]),
            "sites": sorted(parent["result"].get("profile", {})),
            "remaining": self.cfg["budget"] - self.run.count(),
            "recent": prior,
            "objective": "wt2" if self.mode == "rtn" else "fit3",
        }

        def check(p):
            plan(p, residual)
            at(parent["result"], p["site"])
            if parent["result"].get("profile"):
                require(
                    p["metric"] in at(parent["result"], p["site"])["metrics"],
                    "No matching parent observable",
                )
            compile_feasible(p, preview(parent["source"], p))
            return p

        def compile_feasible(proposal, a):
            def cached(source, c):
                handle = self.eval.handle(
                    "C", source, context=diagnostic(dict(proposal, source=a["source"]), c)
                )
                return handle in s["cache"] and "failed" not in s["cache"][handle]

            packet = compile_packet(proposal, a, parent["source"], residual, cached)
            packet["registration"] = proposal
            if not getattr(self.api, "offline", False):
                # Check *both* memory and total size before any paid evaluation.
                # Cached controls may change the selected subset after registration.
                options = self.cfg.get("api", {})
                bounded(
                    "code",
                    {"proposal": proposal, "parent_source": parent["source"]},
                    options,
                    reserve=1024,
                    memory_reserve=1024,
                )
                conditions = packet["certificate"]["conditions"]
                bounded(
                    "analyze",
                    {
                        "proposal": dict(proposal, selected=packet["selected"]),
                        "source": a["source"],
                        "parent_source": parent["source"],
                        "parent_result": brief(at(parent["result"], proposal["site"])),
                        "labels": {k: "higher" for k in conditions},
                        "matches": [h["id"] for h in proposal["explanations"]],
                    },
                    options,
                    reserve=4200 + 2300 * len(conditions),
                    memory_reserve=1024,
                )
            fresh = self.eval.handle("F", a["source"]) not in s["cache"]
            probe = int(
                proposal["probe"]["separate"]
                and self.eval.handle("P", a["source"], context=diagnostic(packet)) not in s["cache"]
            )
            need = (
                packet["certificate"]["cost"]
                + int(fresh) * (1 + int(self.mode == "production"))
                + probe
            )
            if "profile" in parent["result"]:
                require(proposal["scope"] in parse(a["source"]), "Missing target")

            candidate = key(signature(packet["source"]))
            require(
                candidate not in s.get("retired", {}).get(str(residual["parent"]), []),
                "Intervention already retired for this parent. Implement a distinct change.",
            )
            require(
                0 < need <= ctx["remaining"],
                "Packet must fund a new evaluation and fit remaining budget",
            )
            return packet

        proposal = self.ask("plan", ctx, check)
        code = self.ask(
            "code",
            {"parent_source": parent["source"], "proposal": proposal},
            lambda a: compile_feasible(proposal, a),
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
        failures = []
        for index, name in enumerate(names):
            try:
                result, is_new = self.eval.call(
                    "F" if index == 0 else "C",
                    by_id[name]["source"],
                    tag,
                    context=None if not index else diagnostic(packet, by_id[name]),
                )
                observations[name] = brief(at(result, packet["site"]))
                if index == 0:
                    primary, fresh = result, is_new
            except FailedEvaluation:
                failures.append(name)
        probe = observations.get(names[0])
        if packet["probe"]["separate"]:
            try:
                probe = brief(self.eval.call("P", source, tag, context=diagnostic(packet))[0])
            except FailedEvaluation:
                failures.append("probe")
        base_result = brief(at(parent["result"], packet["site"]))
        if failures:
            ev = {"probe_pass": False, "allowed": ["UNSAFE"], "failed": failures}
        else:
            ev = evidence(packet, observations, base_result, probe)

        def validate_analysis(obj):
            analysis(obj, ev["allowed"])
            at(parent["result"], obj["required"]["site"])
            if "parent" in obj:
                require(
                    self.mode != "rtn"
                    and type(obj["parent"]) is int
                    and str(obj["parent"]) in s["archive"],
                    "Select a valid archive parent",
                )
            target = obj.get("parent", r["parent"])
            req = obj["required"]
            if not getattr(self.api, "offline", False):
                obligation = {"question": obj["next"], "required": req, "scope": obj["scope"]}
                bounded(
                    "plan",
                    {"residual": obligation, "parent_source": source},
                    self.cfg.get("api", {}),
                    reserve=10000,
                    memory_reserve=1800,
                )
            candidates = [s["archive"][str(target)]["source"]]
            if (
                "parent" not in obj
                and obj["verdict"] != "UNSAFE"
                and primary["score"] < base_result["score"]
            ):
                candidates.append(source)
            for base_source in candidates:
                proposed = apply_edit(base_source, req["probe"]["witness"], obj["scope"])
                require(signature(proposed) != signature(source), "Choose a different successor")
                require(
                    key(signature(proposed)) not in s.get("retired", {}).get(str(target), []),
                    "Retired successor",
                )
            return obj

        # Persist scientific reasoning before calling the hidden evaluator.
        a = self.ask(
            "analyze",
            dict(
                proposal={**pending["plan"], "selected": packet["selected"]},
                source=source,
                parent_source=parent["source"],
                probe=probe,
                parent_result=base_result,
                observations=observations,
                **{k: v for k, v in ev.items() if k != "allowed"},
            ),
            validate_analysis,
        )
        verdict = a["verdict"]
        accepted = promoted = False
        if primary is not None:
            score = primary["score"]
            base = parent["result"]["score"]
            if gate_trigger(self.mode, fresh, score, base):
                try:
                    gate = self.eval.call("G", source, tag, parent["source"])[0]["passed"]
                except FailedEvaluation:
                    # Fail closed. Do not reinterpret execution failure as a measured comparison.
                    gate = "unavailable"
            # Reuse can never qualify a previously rejected branch through another parent.
            eligible = verdict != "UNSAFE" and (
                self.mode != "production" or (fresh and gate is True)
            )
            accepted, promoted = retain(
                score, base, s["archive"][str(s["best"])]["result"]["score"], eligible
            )
        if verdict in ("NO_EFFECT", "UNSAFE") and not packet.get("revisit"):
            retired = s.setdefault("retired", {}).setdefault(str(r["parent"]), [])
            retired.append(key(signature(source)))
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
        next_parent = a.get("parent", rid if accepted else r["parent"])
        question(
            s,
            next_parent,
            a["next"],
            a["priority"],
            a["scope"],
            RESPONSES[verdict],
            [by_id[name] for name in names[1:]],
            origin=rid,
            required=a["required"],
        )
        if accepted and not any(x["status"] == "open" and x["parent"] == rid for x in s["queue"]):
            reopen(s, rid)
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
            if not s["pending"]:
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
