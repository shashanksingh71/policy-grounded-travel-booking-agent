"""Booking-action tools. Each reads or writes the mock DB in agent/state.py.

The tools validate their input and return {"error": ...} instead of raising.
An exception inside a tool would end the conversation; an error message lets the
agent recover and explain the problem to the customer.
"""
from __future__ import annotations

from datetime import date, datetime

from langchain_core.tools import tool

import config
from agent.state import DB


def _departure(record: dict) -> datetime:
    return datetime.fromisoformat(f"{record['departure_date']}T{record['departure_time']}")


def _view(booking_id: str) -> dict:
    """A booking record plus derived fields the agent needs. The derived fields are never stored."""
    record = DB[booking_id]
    hours = (_departure(record) - config.NOW).total_seconds() / 3600
    price = record["base_price"] * (1 - record["discount_applied"] / 100)
    return {
        "booking_id": booking_id,
        **record,
        "hours_until_departure": round(hours, 1),
        "price_after_discount": round(price, 2),
        "current_datetime": config.NOW.isoformat(timespec="minutes"),
    }


def _check(booking_id: str, must_be_confirmed: bool = True) -> dict | None:
    if booking_id not in DB:
        return {"error": f"Booking {booking_id} not found. Check the booking id with the customer."}
    if must_be_confirmed and DB[booking_id]["status"] != "confirmed":
        return {"error": f"Booking {booking_id} is {DB[booking_id]['status']}; it cannot be changed."}
    return None


@tool
def get_booking(booking_id: str) -> dict:
    """Look up a booking record by its id (e.g. "BK-101").

    Returns the stored record plus derived fields: hours_until_departure (from the current
    time), price_after_discount and current_datetime. Call this before acting on a booking.
    """
    if err := _check(booking_id, must_be_confirmed=False):
        return err
    return _view(booking_id)


@tool
def apply_discount(booking_id: str, percent: float, reason: str) -> dict:
    """Set the discount on a confirmed booking to `percent` (e.g. 10 for 10%) and record why.

    The new value replaces any earlier discount; it is not added to it. Only call this after
    search_policy has confirmed that the customer is entitled to exactly this percentage.
    """
    if err := _check(booking_id):
        return err
    if not 0 <= percent <= 100:
        return {"error": "percent must be between 0 and 100"}
    DB[booking_id]["discount_applied"] = percent
    DB[booking_id]["discount_reason"] = reason
    return _view(booking_id)


@tool
def cancel_booking(booking_id: str, refund_percent: float) -> dict:
    """Cancel a confirmed booking and record the refund percentage the policy allows.

    refund_percent is a percentage of the price paid: 100 for a full refund, 50 for half,
    0 for no refund. Look up the cancellation policy with search_policy and check
    hours_until_departure with get_booking first, so that the refund is correct.
    """
    if err := _check(booking_id):
        return err
    if not 0 <= refund_percent <= 100:
        return {"error": "refund_percent must be between 0 and 100"}
    record = DB[booking_id]
    record["status"] = "cancelled"
    record["refund_percent"] = refund_percent
    view = _view(booking_id)
    view["refund_amount"] = round(view["price_after_discount"] * refund_percent / 100, 2)
    return view


@tool
def change_departure_date(booking_id: str, new_date: str, rebooking_fee: float) -> dict:
    """Move a confirmed booking to a new departure date (YYYY-MM-DD). The departure time stays the same.

    rebooking_fee is the date-change fee in rupees the policy requires (0 if the change is
    free). Look up the date-change policy with search_policy first.
    """
    if err := _check(booking_id):
        return err
    try:
        parsed = date.fromisoformat(new_date)
    except ValueError:
        return {"error": f"new_date must be YYYY-MM-DD, got {new_date!r}"}
    if parsed < config.NOW.date():
        return {"error": "new_date is in the past"}
    DB[booking_id]["departure_date"] = parsed.isoformat()
    DB[booking_id]["rebooking_fee"] = rebooking_fee
    return _view(booking_id)


BOOKING_TOOLS = [get_booking, apply_discount, cancel_booking, change_departure_date]


def make_search_policy_tool(retriever):
    """Part 5: the retrieval pipeline becomes just one more tool the agent can call."""

    @tool
    def search_policy(query: str) -> str:
        """Search Archu Travels policy documents (cancellation and refunds, discounts, pricing,
        luggage, date changes) for the rule that answers a question. Write the query as a
        short question about the rule, e.g. "refund for cancelling 30 hours before departure"."""
        chunks = retriever.search(query)
        if not chunks:
            return "No matching policy found."
        # Each chunk is tagged with its id, so the eval harness can see exactly what the agent retrieved.
        return "\n---\n".join(f"[{c['chunk_id']}] ({c['doc_title']})\n{c['text']}" for c in chunks)

    return search_policy


def make_tools(retriever=None) -> list:
    """Return the tool list the agent gets. If a retriever is given, it also gets search_policy (Part 5)."""
    tools = list(BOOKING_TOOLS)
    if retriever is not None:
        tools.append(make_search_policy_tool(retriever))
    return tools


TOOLS = make_tools()
