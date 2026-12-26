"""Pre-registration, evidence constraints and mechanical execution checks."""

import math
import operator
from itertools import combinations

from ..programs.tensor import SIGNATURES, changed
from ..protocol import require
from .controls import validate_and_select

METRICS = ("mse", "weight_mse", "activation_mse", "recovery_norm")
COMPARATORS = {"lt": operator.lt, "le": operator.le, "gt": operator.gt, "ge": operator.ge}


def text(x):
    return isinstance(x, str) and 0 < len(x.strip()) <= 8000


def number(x):
    return type(x) in (float, int) and math.isfinite(x)


def plan(p, residual):
    require(
        set(p)
        == {
            "hypothesis",
            "scope",
            "change",
            "metric",
            "tolerance",
            "conditions",
            "explanations",
            "selected",
            "probe",
        },
        "Use the specified proposal fields only",
    )
    require(text(p["hypothesis"]) and text(p["change"]), "Missing scientific question")
    require(
        p["scope"] in SIGNATURES and residual.get("scope") in (None, p["scope"]),
        "Wrong intervention target",
    )
    require(
        p["metric"] in METRICS and number(p["tolerance"]) and p["tolerance"] >= 0,
        "Bad observable or tolerance",
    )
    probe = p["probe"]
    require(
        probe["metric"] in METRICS
        and probe["op"] in COMPARATORS
        and number(probe["bound"])
        and type(probe["separate"]) is bool,
        "Invalid probe",
    )
    require(
        2 <= len(p["explanations"]) <= 8 and all(text(e["claim"]) for e in p["explanations"]),
        "Missing competing explanations",
    )
    require(1 <= len(p["conditions"]) <= 17, "Invalid condition count")
    for c in p["conditions"]:
        require(
            not (set(c) - {"id", "kind", "change", "scope", "predictions"}),
            "Unknown condition fields",
        )
        if c["kind"] == "control":
            require(text(c["change"]) and c["scope"] in SIGNATURES, "Invalid control")
        require(set(c["predictions"].values()) <= {"lower", "same", "higher"}, "Unknown prediction")
    require(isinstance(p["selected"], list), "Missing control selection")
    # Selection is checked before asking the coder. The packet is rechecked on actual programs.
    optimal = validate_and_select(
        dict(p, source="", conditions=[dict(c, cost=1, source="") for c in p["conditions"]])
    )
    require(
        sorted(p["selected"]) == sorted(c["id"] for c in optimal[1:]),
        "Recompute minimum distinguishing controls and tie-break",
    )
    if residual.get("response") == "ADD_DISCRIMINATOR":
        require(p["selected"], "A new discriminator is mandatory")
    return p


def compile_packet(proposal, code, parent, residual):
    edits = changed(parent, code["source"])
    target = proposal["scope"]
    helper = {"activate": "statistics", "recover": "calibrate"}.get(target)
    require(
        target in edits and edits <= {target, helper},
        "Change only the target scope and its optional helper",
    )
    controls = code["controls"]
    require(
        set(controls) == {c["id"] for c in proposal["conditions"] if c["kind"] == "control"},
        "Provide every control",
    )
    all_conditions = []
    for c in proposal["conditions"]:
        s = code["source"]
        if c["kind"] == "control":
            s = controls[c["id"]]
            require(
                changed(code["source"], s) == {c["scope"]},
                "Control must alter only its declared function",
            )
        all_conditions.append(dict(c, source=s, cost=1))
    packet = dict(proposal, conditions=all_conditions, source=code["source"])
    selected = validate_and_select(packet)
    names = [c["id"] for c in selected]
    require(sorted(names[1:]) == sorted(proposal["selected"]), "Control selection mismatch")
    if residual.get("response") == "ADD_DISCRIMINATOR":
        require(
            any(
                all(changed(old, c["source"]) for old in residual["used_controls"])
                for c in selected[1:]
            ),
            "Prior discriminator repeated",
        )
    for a, b in combinations(selected[1:], 2):
        require(changed(a["source"], b["source"]), "Selected controls must be distinct programs")
    pairs = list(combinations([e["id"] for e in packet["explanations"]], 2))
    matrix = {
        c["id"]: [c["predictions"][a] != c["predictions"][b] for a, b in pairs]
        for c in all_conditions
    }
    packet["certificate"] = {
        "pairs": pairs,
        "distinguishes": matrix,
        "conditions": names,
        "cost": len(names) - 1,
    }
    return packet


def evidence(packet, results, parent, probe_result):
    keys = packet["certificate"]["conditions"]
    primary = results[keys[0]]
    probe = packet["probe"]
    value = probe_result["metrics"][probe["metric"]]
    ok = probe_result["calls"][packet["scope"]] > 0 and COMPARATORS[probe["op"]](
        value, probe["bound"]
    )
    metric = packet["metric"]

    def label(value):
        delta = value - parent["metrics"][metric]
        return "same" if abs(delta) <= packet["tolerance"] else ("lower" if delta < 0 else "higher")

    labels = {k: label(results[k]["metrics"][metric]) for k in keys}
    predictions = {c["id"]: c["predictions"] for c in packet["conditions"]}
    matches = [
        e["id"]
        for e in packet["explanations"]
        if all(predictions[k][e["id"]] == v for k, v in labels.items())
    ]
    supported = matches == [packet["explanations"][0]["id"]]
    improved = primary["score"] < parent["score"]
    equivalent = (
        primary["payload"] == parent["payload"]
        and primary["values"] == parent["values"]
        and primary["metrics"] == parent["metrics"]
    )
    if not ok:
        allowed = ["UNSAFE"]
    elif equivalent:
        allowed = ["NO_EFFECT"]
    elif supported:
        allowed = ["SUPPORTED" if improved else "MEDIATOR_ONLY", "UNRESOLVED"]
    elif improved:
        allowed = ["TARGET_ONLY"]
    else:
        allowed = ["UNRESOLVED"]
    return {
        "labels": labels,
        "matches": matches,
        "improved": improved,
        "equivalent": equivalent,
        "probe_pass": ok,
        "probe_value": value,
        "allowed": allowed,
    }


def analysis(a, allowed):
    require(a["verdict"] in allowed, "Verdict conflicts with the registered observations")
    require(
        text(a["reason"]) and text(a["next"]) and a["scope"] in SIGNATURES,
        "Supply an actionable next response",
    )
    require(type(a["priority"]) is int and 0 <= a["priority"] <= 3, "Bad priority")
    return a
