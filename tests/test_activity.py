"""The plain-language step labels the chat UI shows instead of raw tool calls."""
import json

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent.activity import describe_turn, done_label, raw_trace


def _turn(*calls):
    """Build one turn: an AIMessage per (name, args, result) followed by its ToolMessage."""
    msgs = [HumanMessage("hi")]
    for i, (name, args, result) in enumerate(calls):
        msgs.append(AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"c{i}"}]))
        content = result if isinstance(result, str) else json.dumps(result)
        msgs.append(ToolMessage(content, tool_call_id=f"c{i}", name=name))
    msgs.append(AIMessage("Done."))
    return msgs


def test_cancellation_turn_reads_like_a_receipt():
    msgs = _turn(
        ("get_booking", {"booking_id": "BK-102"}, {"booking_id": "BK-102"}),
        ("search_policy", {"query": "refund 44 h"}, "[cancellation.md#24-to-48-hours-before-departure] (...)\n50%"),
        ("search_policy", {"query": "refund again"}, "[cancellation.md#no-shows] (...)"),
        ("cancel_booking", {"booking_id": "BK-102", "refund_percent": 50}, {"refund_amount": 3750.0}),
    )
    assert describe_turn(msgs) == ["Found booking BK-102", "Checked our cancellation policy",
                                   "Cancelled BK-102 · ₹3,750 refund"]
    assert raw_trace(msgs)[0] == 'get_booking({"booking_id": "BK-102"})'


def test_failed_calls_are_not_shown():
    msgs = _turn(("get_booking", {"booking_id": "BK-999"}, {"error": "Booking BK-999 not found."}))
    assert describe_turn(msgs) == []


def test_discount_and_date_labels():
    assert done_label("apply_discount", {"booking_id": "BK-101", "percent": 10}, {}) == "Applied a 10% discount to BK-101"
    assert done_label("apply_discount", {"booking_id": "BK-101", "percent": 0}, {}) == "Removed the discount on BK-101"
    assert done_label("cancel_booking", {"booking_id": "BK-104"}, {"refund_amount": 0}) == "Cancelled BK-104 · no refund"
    moved = done_label("change_departure_date", {"booking_id": "BK-103", "new_date": "2026-12-28"},
                       {"discount_removed": "..."})
    assert moved == "Moved BK-103 to 28 Dec 2026 · discount removed"
