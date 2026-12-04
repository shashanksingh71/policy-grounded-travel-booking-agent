"""Said-vs-did guard: does a reply claim a booking change that no tool call in this turn made?

Failure class seen in v1 (T01), held-out v1 (H05, H15) and the first customer-voice prompt (T02, T08, T19):
the model writes "I've cancelled your booking" without calling cancel_booking. The graph runs this check
before a reply reaches the customer and, if a claim is unbacked, sends the reply back once for correction.
"""
from __future__ import annotations

import json
import re

from langchain_core.messages import HumanMessage, ToolMessage

_I = r"\b(?:i'?ve|i have|i)\s+(?:just\s+|now\s+|already\s+)?"
_BEEN = r"\b(?:has|have)\s+(?:now\s+|just\s+)?been\s+"
CLAIMS = {
    "cancelled the booking": (
        re.compile(_I + r"cancel+ed\b|" + _BEEN + r"cancel+ed\b|\bis\s+now\s+cancel+ed\b"),
        {"cancel_booking"},
    ),
    "changed the discount": (
        re.compile(_I + r"(?:applied|added|removed)\b[^.\n]{0,60}\bdiscount"
                   r"|\bdiscount\b[^.\n]{0,40}" + _BEEN + r"(?:applied|added|removed)\b"),
        {"apply_discount", "change_departure_date"},  # a date change into the peak period removes it
    ),
    "moved the travel date": (
        re.compile(_I + r"(?:moved|shifted|rescheduled|changed\s+(?:the|your)\s+(?:travel\s+|departure\s+)?date)\b"
                   r"|" + _BEEN + r"(?:moved|shifted|rescheduled)\b"),
        {"change_departure_date"},
    ),
}


def _normalize(text: str) -> str:
    return " ".join(text.replace("’", "'").lower().split())


def successful_tools_this_turn(messages: list) -> set[str]:
    """Names of tools that ran without an error since the customer's last message."""
    start = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=-1)
    ok = set()
    for m in messages[start + 1:]:
        if isinstance(m, ToolMessage):
            try:
                failed = "error" in json.loads(m.content)
            except (TypeError, ValueError):
                failed = False
            if not failed:
                ok.add(m.name)
    return ok


def unbacked_claims(reply: str, messages: list) -> list[str]:
    """Actions the reply says were done that no successful tool call in this turn did."""
    if not isinstance(reply, str) or not reply:
        return []
    text = _normalize(reply)
    done = successful_tools_this_turn(messages)
    return [claim for claim, (pattern, tools) in CLAIMS.items() if pattern.search(text) and not (done & tools)]


def correction_message(claims: list[str]) -> HumanMessage:
    return HumanMessage(
        "[Automatic check, not from the customer] Your reply says you " + " and ".join(claims) +
        ", but no tool call in this turn did that, so nothing has changed yet. If the customer asked for it "
        "and the policy allows it, call the tool now. Otherwise rewrite the reply so it does not claim the action.")
