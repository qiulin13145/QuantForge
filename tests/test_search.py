"""Synthetic protocol fixtures. No model weights, external API calls or credentials required."""

import json

import httpx
import pytest

from quantforge.agents.api import API, totals
from quantforge.cli import audit
from quantforge.programs.tensor import baseline
from quantforge.protocol import RESPONSES, ContractError, gate_trigger, retain
from quantforge.search.contracts import compile_packet, evidence, plan
from quantforge.search.controls import validate_and_select
from quantforge.search.engine import Search, question, queue
from quantforge.search.evaluator import Evaluator, FailedEvaluation
from quantforge.search.store import Run, key


def proposal():
    return {
        "hypothesis": "A ridge improves conditioning",
        "change": "Increase ridge",
        "scope": "reconstruct",
        "explanations": [{"id": "a", "claim": "conditioning"}, {"id": "b", "claim": "rounding"}],
        "conditions": [
            {"kind": "primary", "id": "m", "predictions": {"a": "lower", "b": "lower"}},
            {
                "kind": "control",
                "id": "c",
                "predictions": {"a": "higher", "b": "lower"},
                "scope": "reconstruct",
                "change": "Decrease ridge",
            },
        ],
        "selected": ["c"],
        "metric": "mse",
        "tolerance": 0.0,
        "probe": {"metric": "mse", "op": "lt", "bound": 1.0, "separate": False},
    }


def code(parent):
    return {
        "source": parent.replace("0.01", "0.04"),
        "controls": {"c": parent.replace("0.01", "0.001")},
    }


def result(score, error, payload):
    return {
        "score": score,
        "metrics": {"mse": error},
        "values": {"test": score},
        "payload": payload,
        "calls": {"reconstruct": 1},
    }


class Stub:
    def __init__(self):
        self.ctx = []

    def ask(self, phase, ctx, seed):
        self.ctx.append((phase, ctx))
        assert "private-transfer" not in json.dumps(ctx)
        if phase == "choose":
            return {"residual": ctx["queue"][0]["id"], "reason": "test priority"}
        if phase == "plan":
            return proposal()
        if phase == "code":
            return code(ctx["parent_source"])
        if phase == "analyze":
            assert "gate" not in ctx
            return {
                "verdict": ctx["allowed"][0],
                "reason": "measured",
                "next": "Vary ridge",
                "scope": "reconstruct",
                "priority": 3,
            }
        raise AssertionError(phase)


def setup(root, passing=True, mode="production", fail=False):
    cfg = {
        "mode": mode,
        "budget": 4,
        "rounds": 1,
        "seed": 0,
        "visible": {"name": "visible"},
        "transfer": {"name": "private-transfer"},
    }
    run = Run(root, cfg, key(cfg))
    api = Stub()

    def fake(request, timeout):
        if request["kind"] == "bf16":
            return {"test": 1.0}
        if request["kind"] == "G":
            assert api.ctx[-1][0] == "analyze"
            return result(
                0.1 if passing and "0.04" in request["source"] else 0.2, 17.0, "private-transfer"
            )
        if request["kind"] == "C":
            return result(0.2, 0.4, "control")
        if "0.04" in request["source"]:
            if fail:
                return {"entry_failure": "ValueError", "reason": "operand"}
            return result(0.1, 0.1, "new")
        return result(0.2, 0.2, "parent")

    return Search(run, api, Evaluator(run, fake))


@pytest.mark.parametrize("passing", [True, False])
def test_full_round(tmp_path, passing):
    search = setup(tmp_path, passing)
    best = search.search()
    assert best["result"]["score"] == (0.1 if passing else 0.2)
    row = search.s["history"][0]
    assert row["verdict"] == "SUPPORTED" and row["promoted"] == passing
    assert audit(tmp_path)["costs"] == {"F": 1, "C": 1, "G": 1}
    assert queue(search.s, "production")[0]["response"] == RESPONSES["SUPPORTED"]
    assert search.s["cache"][search.s["ledger"][-1]["id"]] == {"passed": passing}
    assert search.run.count() == 3
    assert setup(tmp_path, passing).search() == best
    assert audit(tmp_path)["calls"] == 3
    packet_file = tmp_path / (row["packet"] + ".json")
    packet_file.write_text("{}")
    with pytest.raises(ContractError):
        audit(tmp_path)


def test_unsafe_entry_keeps_parent(tmp_path):
    search = setup(tmp_path, fail=True)
    search.search()
    assert search.s["best"] == 0 and search.s["history"][0]["verdict"] == "UNSAFE"
    assert audit(tmp_path)["costs"] == {"F": 0, "E": 1}
    assert queue(search.s, search.mode)[0]["response"] == "RESTORE_PARENT"


def test_gates_are_strict_and_separate_from_promotion():
    assert not gate_trigger("production", False, 1, 2)
    assert not gate_trigger("production", True, 1, 1)
    assert not gate_trigger("comparison", True, 1, 2)
    assert retain(2, 3, 1, True) == (True, False)
    assert retain(1, 2, 1, True) == (True, False)
    assert retain(1, 2, 3, False) == (False, False)


def test_interruption_and_resume(tmp_path):
    search = setup(tmp_path)
    search.initialize()
    original = search.api.ask

    def interrupt(phase, ctx, seed):
        if phase == "analyze":
            raise KeyboardInterrupt
        return original(phase, ctx, seed)

    search.api.ask = interrupt
    with pytest.raises(KeyboardInterrupt):
        search.step()
    assert search.run.count() == 2
    resumed = setup(tmp_path)
    resumed.search()
    assert [x[0] for x in resumed.api.ctx] == ["analyze"]
    assert resumed.s["best"] == 1 and resumed.run.count() == 3
    with pytest.raises(ContractError):
        Run(tmp_path, {}, "different")


def test_no_duplicate_charges_or_budget_overflow(tmp_path):
    search = setup(tmp_path)
    search.search()
    source = baseline("gptq")
    _, fresh = search.eval.call("F", source, "later")
    assert not fresh
    search.run.reserve("C", "next", 1, "test")
    with pytest.raises(ContractError):
        search.search()
    search.run.finish({"failed": "interrupted"}, "failed")
    with pytest.raises(ContractError):
        search.run.reserve("F", "over", 1, "test")
    assert search.run.count() == 4


def test_min_cost_and_control_ties():
    p = proposal()
    p["source"] = ""
    m, c = p["conditions"]
    m["cost"] = 1
    c.update(source="", cost=2)
    p["conditions"].extend([dict(c, id="z", cost=1), dict(c, id="b", cost=1)])
    assert [x["id"] for x in validate_and_select(p)] == ["m", "b"]
    m["predictions"]["b"] = "higher"
    assert len(validate_and_select(p)) == 1
    c["cost"] = float("nan")
    with pytest.raises(ContractError):
        validate_and_select(p)


def test_reject_inadequate_controls_and_multifunction_edits():
    s = baseline("gptq")
    p = proposal()
    p["selected"] = []
    with pytest.raises(ContractError):
        plan(p, {})
    p = proposal()
    c = code(s)
    c["controls"]["c"] = c["controls"]["c"].replace("nearest(x)", "x")
    with pytest.raises(ContractError):
        compile_packet(p, c, s, {})
    p["conditions"][1]["predictions"]["a"] = "lower"
    with pytest.raises(ContractError):
        plan(p, {})


@pytest.mark.parametrize(
    "score,mse,payload,expected",
    [
        (0.1, 0.1, "new", "SUPPORTED"),
        (0.1, 0.3, "new", "TARGET_ONLY"),
        (0.3, 0.1, "new", "MEDIATOR_ONLY"),
        (0.2, 0.2, "parent", "NO_EFFECT"),
        (0.3, 0.3, "new", "UNRESOLVED"),
        (0.1, 1.2, "new", "UNSAFE"),
    ],
)
def test_evidence(score, mse, payload, expected):
    s = baseline("gptq")
    p = compile_packet(proposal(), code(s), s, {})
    m = result(score, mse, payload)
    ev = evidence(p, {"m": m, "c": result(0.1, 0.3, "c")}, result(0.2, 0.2, "parent"), m)
    assert ev["allowed"][0] == expected


def test_api_roles_retry_and_accounting(tmp_path, monkeypatch):
    calls = []

    def post(url, **kw):
        calls.append(kw)
        if len(calls) == 1:
            raise httpx.ConnectTimeout("timeout")
        payload = {
            "choices": [{"message": {"content": '{"ok":true}'}}],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 3,
                "prompt_tokens_details": {"cached_tokens": 4},
            },
        }
        return httpx.Response(200, request=httpx.Request("POST", url), json=payload)

    monkeypatch.setattr("httpx.post", post)
    monkeypatch.setattr("time.sleep", lambda n: None)
    monkeypatch.setenv("TEST_KEY", "local-test")
    cfg = {k: {"model": k, "key_env": "TEST_KEY", "send_seed": True} for k in ("proposer", "coder")}
    backend = API(cfg, tmp_path)
    for phase in ("code", "analyze"):
        assert backend.ask(phase, {}, 42)["ok"]
    assert calls[0]["json"] == calls[1]["json"]
    assert calls[2]["json"]["model"] == "proposer" and calls[1]["json"]["model"] == "coder"
    assert calls[0]["json"]["seed"] == 42
    assert totals(tmp_path)["coder"] == {
        "attempts": 2,
        "unreported": 1,
        "input": 10,
        "output": 3,
        "cached": 4,
        "reasoning": 0,
    }
    assert "local-test" not in (tmp_path / "usage.jsonl").read_text()


def test_queue_priority_and_scope():
    s = {"queue": [], "best": 1}
    question(s, 1, "a", 2)
    question(s, 0, "b", 3)
    question(s, 1, "c", 2)
    assert [q["id"] for q in queue(s, "production")] == [1, 0, 2]
    assert [q["id"] for q in queue(s, "rtn")] == [0, 2]


def test_transfer_checkpoints_never_feed_search(tmp_path):
    search = setup(tmp_path, mode="rtn")
    search.initialize()
    search.s["ledger"].extend(
        {"id": str(i), "cost": 1, "kind": "C", "status": "done", "packet": "p"} for i in range(20)
    )
    search.run.config["budget"] = 20
    search.checkpoints()
    assert list(search.s["heldout"]) == ["20"]
    assert search.run.count() == 20 and not search.api.ctx


def test_failed_transfer_cannot_admit(tmp_path):
    search = setup(tmp_path)
    orig = search.eval.execute

    def fail(req, timeout):
        if req["kind"] == "G":
            raise FailedEvaluation("worker error")
        return orig(req, timeout)

    search.eval.execute = fail
    search.search()
    assert search.s["best"] == 0 and search.s["history"][0]["gate"] == "unavailable"
    assert search.run.count() == 3


def test_repeat_retired_intervention_is_rejected_before_evaluation(tmp_path):
    search = setup(tmp_path, fail=True)
    search.search()
    with pytest.raises(ContractError, match="Three invalid code replies"):
        search.step()
    assert search.run.count() == 1
    assert "already retired" in search.s["pending"]["rejected"][-1]["correction"]


def test_reformat_does_not_create_a_fresh_call(tmp_path):
    search = setup(tmp_path)
    search.initialize()
    _, fresh = search.eval.call("F", "# harmless change\n" + baseline("gptq"), "later")
    assert not fresh and search.run.count() == 0 and len(search.s["ledger"]) == 1


def test_prompt_example_passes_registration():
    from quantforge.agents.prompts import PLAN

    example, _ = json.JSONDecoder().raw_decode(PLAN[PLAN.index("{") :])
    plan(example, {})
