"""Pre-registration, evidence constraints and mechanical execution checks."""

import ast
import math
import operator
from itertools import combinations

from ..programs.tensor import LAYER, SIGNATURES, changed, parse
from ..protocol import require
from .controls import validate_and_select

METRICS = (
    "mse",
    "weight_mse",
    "activation_mse",
    "ridge",
    "inverse_error",
    "max_block_increase",
    "block_violations",
    "code_changes",
    "kl",
)
MAP_PROBES = ("map_violations", "max_map_increase")
COMPARATORS = {"lt": operator.lt, "le": operator.le, "gt": operator.gt, "ge": operator.ge}


def text(x):
    return isinstance(x, str) and 0 < len(x.strip()) <= 8000


def number(x):
    return type(x) in (float, int) and math.isfinite(x)


def witness(body, target):
    """Proposer-owned implementation contract, checked before the coder sees a measurement."""
    require(text(body), "Missing required formula")
    try:
        nodes = ast.parse(body).body
    except SyntaxError as exc:
        raise ValueError("Invalid witness") from exc
    require(
        nodes and all(type(n) is ast.FunctionDef and n.name in SIGNATURES for n in nodes),
        "Expected function definitions",
    )
    funcs = {n.name: ast.dump(n) for n in nodes}
    require(len(funcs) == len(nodes) and target in funcs, "Missing target in witness")
    return funcs


def apply_edit(parent, specification, target):
    """Compile a witness in context before accepting an obligation or spending calls."""
    funcs = parse(parent)
    witness(specification, target)
    for node in ast.parse(specification).body:
        funcs[node.name] = node
    out = "\n\n".join(ast.unparse(f) for f in funcs.values()) + "\n"
    edits = changed(parent, out)
    helper = {"activate": "statistics"}.get(target)
    allowed = set(LAYER) if target in LAYER else {target, helper}
    require(
        target in edits and edits <= allowed,
        "Witness must change its target and only permitted helpers",
    )
    bind(out, edits, specification, target)
    return out


def preview(parent, p):
    source = parent if p.get("revisit") else apply_edit(parent, p["probe"]["witness"], p["scope"])
    controls = {
        c["id"]: apply_edit(source, c["witness"], c["scope"])
        for c in p["conditions"]
        if c["kind"] == "control" and "arm" not in c
    }
    return {"source": source, "controls": controls}


def bind(source, edits, specification, target):
    functions = parse(source)
    require(
        edits <= functions.keys()
        and {n: ast.dump(functions[n]) for n in edits} == witness(specification, target),
        "Implementation differs from pre-registered formula",
    )


def predicate(probe, scope):
    if probe["metric"] in MAP_PROBES:
        require(scope == "transform", "Map checks require a transform edit")
    if scope == "transform":
        require(
            probe["metric"] not in ("block_violations", "max_block_increase", "code_changes"),
            "A4 probes cannot certify a map",
        )
    require(
        probe["metric"] in METRICS + MAP_PROBES
        and probe["op"] in COMPARATORS
        and number(probe["bound"]),
        "Invalid probe predicate",
    )


def plan(p, residual):
    require(
        set(p) - {"revisit"}
        == {
            "site",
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
    site = p["site"]
    require(
        set(site) == {"layer", "projection"}
        and type(site["layer"]) is int
        and site["layer"] >= 0
        and site["projection"] in {x + "_proj" for x in ("q", "k", "v", "o", "gate", "up", "down")},
        "Invalid site",
    )
    if p["scope"] in LAYER:
        require(
            p["metric"] == "kl" and probe["metric"] == "kl",
            "Measure decoder hook edits on global KL",
        )
    if p["scope"] == "schedule":
        require(
            site["projection"] in ("gate_proj", "up_proj", "down_proj"),
            "Schedule affects only MLP inputs",
        )
    predicate(probe, p["scope"])
    require(
        type(probe["separate"]) is bool and type(p.get("revisit", False)) is bool,
        "Use boolean flags",
    )
    require(
        set(probe) == {"metric", "op", "bound", "separate", "witness"}, "Incorrect probe fields"
    )
    if p.get("revisit"):
        require(
            not residual.get("required") and (probe["separate"] or p["selected"]),
            "A revisit needs a new diagnostic and no pending edit",
        )
        require(probe["witness"] is None, "Revisit has no edit")
    else:
        witness(probe["witness"], p["scope"])
    if residual.get("required"):
        require(probe["separate"], "An inherited edit requires a separate execution probe")
        req = residual["required"]
        require(
            p["site"] == req["site"] and all(probe[k] == req["probe"][k] for k in req["probe"]),
            "Do not weaken an inherited requirement",
        )
    require(
        2 <= len(p["explanations"]) <= 8 and all(text(e["claim"]) for e in p["explanations"]),
        "Missing competing explanations",
    )
    for account in p["explanations"]:
        require(
            set(account) == {"id", "claim"}
            and text(account["id"])
            and len(account["id"].encode("utf-8")) <= 48,
            "Use short explanation IDs",
        )
    require(1 <= len(p["conditions"]) <= 17, "Invalid condition count")
    for c in p["conditions"]:
        require(
            isinstance(c["id"], str) and len(c["id"].encode("utf-8")) <= 48,
            "Use short condition IDs",
        )
        require(
            not (set(c) - {"id", "kind", "change", "scope", "predictions", "arm", "witness"}),
            "Unknown condition fields",
        )
        if c["kind"] == "control":
            if c["scope"] in LAYER:
                require(p["metric"] == "kl", "Measure decoder hook edits on global KL")
            if c["scope"] == "schedule":
                require(
                    site["projection"] in ("gate_proj", "up_proj", "down_proj"),
                    "Schedule affects only MLP inputs",
                )
            if "arm" in c:
                require(
                    c["arm"] in ("a_only", "w_only")
                    and p["metric"] == "mse"
                    and "witness" not in c,
                    "Precision controls only diagnose local MSE",
                )
                require(
                    c["scope"] == ("activate" if c["arm"] == "w_only" else "reconstruct"),
                    "Arm scope mismatch",
                )
            else:
                witness(c["witness"], c["scope"])
            require(text(c["change"]) and c["scope"] in SIGNATURES, "Invalid control")
        else:
            require(set(c) == {"kind", "id", "predictions"}, "Invalid primary")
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


def intervention(c):
    if "arm" in c:
        return c["arm"]
    return witness(c["witness"], c["scope"])


def compile_packet(proposal, code, parent, residual, cached=None):
    plan(proposal, residual)
    edits = changed(parent, code["source"])
    target = proposal["scope"]
    helper = {"activate": "statistics"}.get(target)
    allowed = set(LAYER) if target in LAYER else {target, helper}
    if proposal.get("revisit"):
        require(not edits, "Revisit must use unchanged parent")
    else:
        require(
            target in edits and edits <= allowed, "Change only registered scope and paired helpers"
        )
        bind(code["source"], edits, proposal["probe"]["witness"], target)
    if edits:
        # An altered program structure (as opposed to tuning scalars),
        # changed routing or a different hook site needs a live check.
        def structure(body):
            tree = ast.parse(body)
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and type(node.value) is float:
                    node.value = 0.0
            return {node.name: ast.dump(node) for node in tree.body}

        if (
            target in LAYER
            or target in ("transform", "schedule")
            or structure(parent) != structure(code["source"])
        ):
            require(
                proposal["probe"]["separate"], "Structural edits need a separate execution probe"
            )
    if target in LAYER:
        require("layer" in parse(code["source"]), "Missing decoder hook")
    controls = code["controls"]
    require(
        set(controls)
        == {c["id"] for c in proposal["conditions"] if c["kind"] == "control" and "arm" not in c},
        "Provide every control",
    )
    all_conditions = []
    for c in proposal["conditions"]:
        s = code["source"]
        if c["kind"] == "control" and "arm" not in c:
            s = controls[c["id"]]
            require(
                changed(code["source"], s) == {c["scope"]},
                "Control must alter only its declared function",
            )
            bind(s, {c["scope"]}, c["witness"], c["scope"])
        cold = not cached or c["kind"] == "primary" or not cached(s, c)
        all_conditions.append(dict(c, source=s, cost=int(cold)))
    packet = dict(proposal, conditions=all_conditions, source=code["source"])
    selected = validate_and_select(packet)
    names = [c["id"] for c in selected]
    packet["selected"] = names[1:]
    require(
        not proposal.get("revisit")
        or any(c["cost"] for c in selected[1:])
        or proposal["probe"]["separate"],
        "Revisit needs fresh measurements",
    )
    if residual.get("response") == "ADD_DISCRIMINATOR":
        require(
            any(
                all(intervention(old) != intervention(c) for old in residual["used_controls"])
                for c in selected[1:]
            ),
            "Prior discriminator repeated",
        )
    for a, b in combinations(selected[1:], 2):
        require(
            a.get("arm") != b.get("arm") or changed(a["source"], b["source"]),
            "Selected controls must be distinct programs",
        )
    pairs = list(combinations([e["id"] for e in packet["explanations"]], 2))
    matrix = {
        c["id"]: [c["predictions"][a] != c["predictions"][b] for a, b in pairs]
        for c in all_conditions
    }
    packet["certificate"] = {
        "pairs": pairs,
        "distinguishes": matrix,
        "conditions": names,
        "cost": sum(c["cost"] for c in selected[1:]),
    }
    return packet


def evidence(packet, results, parent, probe_result):
    keys = packet["certificate"]["conditions"]
    primary = results[keys[0]]
    probe = packet["probe"]
    value = probe_result["metrics"].get(probe["metric"])
    ok = (
        number(value)
        and probe_result["calls"].get(packet["scope"], 0) > 0
        and COMPARATORS[probe["op"]](value, probe["bound"])
    )
    for c in packet["conditions"]:
        if c["kind"] == "control" and c["id"] in keys and "arm" not in c:
            ok = ok and results[c["id"]]["calls"].get(c["scope"], 0) > 0
    metric = packet["metric"]

    def label(value):
        delta = value - parent["metrics"][metric]
        return "same" if abs(delta) <= packet["tolerance"] else ("lower" if delta < 0 else "higher")

    if not number(parent["metrics"].get(metric)) or any(
        not number(results[k]["metrics"].get(metric)) for k in keys
    ):
        return {"allowed": ["UNSAFE"], "probe_pass": False, "failure": "Unobserved metric"}
    labels = {k: label(results[k]["metrics"][metric]) for k in keys}
    predictions = {c["id"]: c["predictions"] for c in packet["conditions"]}
    matches = [
        e["id"]
        for e in packet["explanations"]
        if all(predictions[k][e["id"]] == v for k, v in labels.items())
    ]
    # The primary signature and identification by all selected controls
    # are distinct. A useful primary can survive an inconclusive test.
    focal = packet["explanations"][0]["id"]
    signature = labels[keys[0]] == predictions[keys[0]][focal]
    supported = matches == [focal]
    improved = primary["score"] < parent["score"]
    equivalent = (
        primary.get("behavior", primary["payload"]) == parent.get("behavior", parent["payload"])
        and primary["values"] == parent["values"]
    )
    if not ok:
        allowed = ["UNSAFE"]
    elif equivalent and not packet.get("revisit"):
        allowed = ["NO_EFFECT"]
    elif supported:
        allowed = ["SUPPORTED" if improved else "MEDIATOR_ONLY"]
    elif improved and (not signature or len(matches) == 1):
        # A unique rival explains the control vector even if its primary
        # prediction coincides with the focal one. The gain survives, the
        # focal explanation does not.
        allowed = ["TARGET_ONLY"]
    else:
        allowed = ["UNRESOLVED"]
    return {
        "labels": labels,
        "matches": matches,
        "focal_match": supported,
        "primary_signature": signature,
        "improved": improved,
        "equivalent": equivalent,
        "probe_pass": ok,
        "probe_value": value,
        "allowed": allowed,
    }


def analysis(a, allowed):
    req = a["required"]
    require(
        set(req) == {"site", "probe"} and set(req["probe"]) == {"metric", "op", "bound", "witness"},
        "Register the successor witness and predicate",
    )
    predicate(req["probe"], a["scope"])
    witness(req["probe"]["witness"], a["scope"])
    site = req["site"]
    require(
        set(site) == {"layer", "projection"}
        and type(site["layer"]) is int
        and site["layer"] >= 0
        and site["projection"] in {x + "_proj" for x in ("q", "k", "v", "o", "gate", "up", "down")},
        "Invalid successor site",
    )
    if a["scope"] in LAYER:
        require(req["probe"]["metric"] == "kl", "Measure decoder hook edits on global KL")
    if a["scope"] == "schedule":
        require(
            site["projection"] in ("gate_proj", "up_proj", "down_proj"),
            "Schedule affects only MLP inputs",
        )
    require(a["verdict"] in allowed, "Verdict conflicts with the registered observations")
    require(
        text(a["reason"]) and text(a["next"]) and a["scope"] in SIGNATURES,
        "Supply an actionable next response",
    )
    require(type(a["priority"]) is int and 0 <= a["priority"] <= 3, "Bad priority")
    return a
