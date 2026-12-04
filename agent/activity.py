"""Plain-language descriptions of what the agent did in a turn, for customers watching the chat.

The UI shows these instead of raw tool calls: "Checked our cancellation policy" rather than
search_policy({"query": ...}). Failed tool calls are left out, since nothing happened.
"""
from __future__ import annotations

import json
import re
from datetime import date

from langchain_core.messages import AIMessage, ToolMessage

POLICY_TOPICS = {
    "cancellation": "cancellation policy",
    "discounts": "discount policy",
    "pricing": "fares and pricing",
    "luggage": "luggage policy",
    "rebooking": "date-change policy",
}
_FIRST_CHUNK = re.compile(r"\[(\w+)\.md#")


def progress_label(name: str, args: dict) -> str:
    """Shown while a tool is running."""
    bid = args.get("booking_id", "")
    return {
        "get_booking": f"Looking up booking {bid}",
        "search_policy": "Checking our policies",
        "cancel_booking": f"Cancelling {bid}",
        "apply_discount": f"Updating the discount on {bid}",
        "change_departure_date": f"Moving {bid} to a new date",
    }.get(name, "Working on it")


def _parse(content) -> dict | str:
    if isinstance(content, (dict, list)):
        return content
    try:
        return json.loads(content)
    except (TypeError, ValueError):
        return str(content)


def nice_date(iso: str) -> str:
    """2026-12-28 -> 28 Dec 2026 (falls back to the input if it isn't a date)."""
    try:
        d = date.fromisoformat(iso)
    except (TypeError, ValueError):
        return iso or "a new date"
    return f"{d.day} {d:%b %Y}"


def _money(x: float) -> str:
    return f"₹{x:,.0f}"


def done_label(name: str, args: dict, result) -> str | None:
    """Shown after a tool finished. None when the call failed or is not worth showing."""
    data = _parse(result)
    if isinstance(data, dict) and "error" in data:
        return None
    bid = args.get("booking_id", "")
    if name == "get_booking":
        return f"Found booking {bid}"
    if name == "search_policy":
        m = _FIRST_CHUNK.search(data if isinstance(data, str) else json.dumps(data))
        return f"Checked our {POLICY_TOPICS.get(m.group(1), 'policies') if m else 'policies'}"
    if name == "cancel_booking":
        amount = data.get("refund_amount") if isinstance(data, dict) else None
        return f"Cancelled {bid}" + (f" · {_money(amount)} refund" if amount else " · no refund")
    if name == "apply_discount":
        pct = args.get("percent", 0)
        return f"Removed the discount on {bid}" if not pct else f"Applied a {pct:g}% discount to {bid}"
    if name == "change_departure_date":
        label = f"Moved {bid} to {nice_date(args.get('new_date', ''))}"
        if isinstance(data, dict) and data.get("discount_removed"):
            label += " · discount removed"
        return label
    return None


def describe_turn(messages: list) -> list[str]:
    """Readable steps for one turn's messages (AI tool calls paired with their tool results)."""
    calls = {}
    steps: list[str] = []
    for m in messages:
        if isinstance(m, AIMessage):
            for c in m.tool_calls:
                calls[c["id"]] = c
        elif isinstance(m, ToolMessage) and m.tool_call_id in calls:
            c = calls[m.tool_call_id]
            label = done_label(c["name"], c["args"], m.content)
            if label and label not in steps:  # two policy searches on one topic read as one step
                steps.append(label)
    return steps


def raw_trace(messages: list) -> list[str]:
    """The technical view: every tool call with its arguments."""
    return [f"{c['name']}({json.dumps(c['args'], ensure_ascii=False)})"
            for m in messages if isinstance(m, AIMessage) for c in m.tool_calls]
