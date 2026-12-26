"""Frozen search contract. Smaller objective values are better."""

from typing import Any

Condition = dict[str, Any]


class ContractError(ValueError):
    """A proposal or evaluator violated the execution contract."""


RESPONSES = {
    "SUPPORTED": "EXTEND_OR_COMPOSE",
    "TARGET_ONLY": "REPAIR_EXPLANATION",
    "MEDIATOR_ONLY": "REPAIR_TRANSFER",
    "NO_EFFECT": "RETIRE_INTERVENTION",
    "UNRESOLVED": "ADD_DISCRIMINATOR",
    "UNSAFE": "RESTORE_PARENT",
}


def require(condition, message):
    if not condition:
        raise ContractError(message)


def gate_trigger(mode, fresh, score, parent_score):
    return mode == "production" and fresh and score < parent_score


def retain(score, parent_score, best_score, passed):
    admitted = score < parent_score and passed
    return admitted, admitted and score < best_score
