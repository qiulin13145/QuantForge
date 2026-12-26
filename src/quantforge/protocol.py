"""Pre-registration, minimum-cost experimental design and evidence rules."""

import math
import operator
from itertools import combinations


class ContractError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise ContractError(message)


RESPONSES = {
    "SUPPORTED": "extend or compose",
    "TARGET_ONLY": "repair the explanation",
    "MEDIATOR_ONLY": "repair transfer to the target",
    "NO_EFFECT": "retire this intervention",
    "UNRESOLVED": "add a new discriminator",
    "UNSAFE": "restore the parent",
}
COMPARE = {"lt": operator.lt, "le": operator.le, "gt": operator.gt, "ge": operator.ge}


def select(conditions, cached=()):
    """Minimize the number of new controls over the registered pool. Break ties by count and then by name."""
    names = sorted(set(conditions) - {"main"})
    require(len(names) <= 16, "At most 16 proposed controls")
    predictions = {k: v["predictions"] for k, v in conditions.items()}
    n = len(predictions["main"])
    pairs = list(combinations(range(n), 2))

    def separates(subset):
        return all(
            any(predictions[c][i] != predictions[c][j] for c in ("main", *subset)) for i, j in pairs
        )

    subsets = (s for k in range(len(names) + 1) for s in combinations(names, k) if separates(s))
    best = min(subsets, key=lambda s: (len(set(s) - set(cached)), len(s), s), default=None)
    require(best is not None, "Controls do not separate all explanations")
    return list(best)


def check_rule(rule):
    if rule is not None:
        require(
            rule["metric"].strip() and rule["op"] in COMPARE and math.isfinite(rule["bound"]),
            "Register a numeric test",
        )


def validate_plan(plan, question, revisit):
    e, cs = plan["explanations"], plan["conditions"]
    require(
        plan["hypothesis"].strip() and 2 <= len(set(e)) == len(e) and all(x.strip() for x in e),
        "Register distinct explanations",
    )
    require(
        plan["metric"].strip() and 0 <= plan["tolerance"] < math.inf,
        "Specify observable and tolerance",
    )
    for name, c in cs.items():
        labels = c["predictions"]
        require(
            name.strip()
            and c["change"].strip()
            and len(labels) == len(e)
            and set(labels) <= {"lower", "same", "higher"},
            "Predict a direction per explanation",
        )
        if "reference" in c:
            require(math.isfinite(c["reference"]), "Nonfinite comparison reference")
    require(sorted(plan["selected"]) == select(cs), "Select a minimum distinguishing set")
    check_rule(plan.get("entry"))
    rule = plan.get("probe")
    check_rule(rule)
    if rule:
        require(type(rule["separate"]) is bool, "Choose inline or separate probe")
    if plan.get("probe_only"):
        require(
            revisit
            and rule
            and rule["separate"]
            and not plan["selected"]
            and not plan.get("entry"),
            "Probe-only requires a single revisit probe",
        )
    if "change" in question:
        require(
            not revisit
            and cs["main"]["change"] == question["change"]
            and rule == question["probe"],
            "Honor the required edit and probe",
        )
        if question["response"] == RESPONSES["UNRESOLVED"]:
            require(plan["selected"], "Add a discriminator")


def implement(source, edits, plan, revisit):
    """Apply exact edits. Only the isolated worker imports generated Python."""

    def apply(text, changes):
        for old, new in changes:
            require(old and text.count(old) == 1, "Use a unique edit anchor")
            text = text.replace(old, new, 1)
        compile(text, "program.py", "exec")
        return text

    main = apply(source, edits["main"])
    require(
        (main == source) == revisit, "Keep the revisited program fixed or edit a fresh candidate"
    )
    tests = edits.get("experiment", "")
    compile(tests, "experiment.py", "exec")
    require(tests.strip() or plan.get("site"), "Supply an experiment or a projection site")
    controls = {k: apply(main, edits[k]) for k in plan["selected"]}
    require(len({main, *controls.values()}) == len(controls) + 1, "Use distinct interventions")
    return {"main": main, **controls}


def test(rule, values):
    return COMPARE[rule["op"]](values[rule["metric"]], rule["bound"])


def evidence(plan, parent, result, *, revisit=False):
    """Compute signatures independently of admission to the executable frontier."""
    checks = result.get("checks", {})
    errors = [v["failed"] for v in (result, *checks.values()) if "failed" in v]
    if errors:
        return "UNSAFE", {"errors": errors}
    if "entry_failure" in result:
        return "UNSAFE", {"entry_failure": result["entry_failure"]}
    main = result["metrics"]
    if plan.get("entry") and not test(plan["entry"], main):
        return "UNSAFE", {"entry_failure": "threshold"}
    rule = plan.get("probe")
    observed = {}
    if rule:
        check = checks["P"] if rule["separate"] and not plan.get("probe_only") else result
        val = check["metrics"][rule["metric"]]
        old = check["reference"][rule["metric"]]
        changed = not math.isclose(val, old, rel_tol=1e-7, abs_tol=1e-12)
        passed = (revisit or changed) and test(rule, check["metrics"])
        observed.update(
            probe_value=val, reverted_value=old, probe_changed=changed, probe_pass=passed
        )
        if not passed:
            return "UNSAFE", observed
    cs = plan["conditions"]
    labels = {}
    for k in ("main", *plan["selected"]):
        c = cs[k]
        metric = c.get("metric", plan["metric"])
        value = (main if k == "main" else checks["C:" + k]["metrics"])[metric]
        ref = c["reference"] if "reference" in c else result["reference"][metric]
        delta = value - ref
        labels[k] = (
            "same" if abs(delta) <= plan["tolerance"] else ("lower" if delta < 0 else "higher")
        )
    matches = [
        i
        for i in range(len(plan["explanations"]))
        if all(cs[k]["predictions"][i] == v for k, v in labels.items())
    ]
    gain = result["score"] < parent["score"]
    equivalent = result["behavior"] == parent["behavior"] and result["values"] == parent["values"]
    # A new diagnosis of the same program can resolve a question without a score change.
    if equivalent and labels["main"] == "same" and (not revisit or matches):
        verdict = "NO_EFFECT"
    elif matches == [0]:
        verdict = "SUPPORTED" if gain else "MEDIATOR_ONLY"
    elif gain and (labels["main"] != cs["main"]["predictions"][0] or len(matches) == 1):
        verdict = "TARGET_ONLY"
    else:
        verdict = "UNRESOLVED"
    return verdict, dict(
        observed, labels=labels, matches=matches, improved=gain, equivalent=equivalent
    )


def upstream(source):
    """A reusable build may differ only in its final, standalone callback."""
    import ast
    import hashlib

    tree = ast.parse(source)
    tree.body = [
        n for n in tree.body if not (isinstance(n, ast.FunctionDef) and n.name == "finalize")
    ]
    return hashlib.sha256(ast.dump(tree).encode()).hexdigest()
