"""The graph State schema and the mock booking "database".

DB is a plain dict (booking_id -> record). The tools in agent/tools.py read and mutate it,
and the eval harness resets it before every task and inspects it afterwards.
"""
from __future__ import annotations

import copy
from typing import Annotated, NotRequired, TypedDict

from langgraph.graph.message import add_messages

# Record shape (every task's goal state is expressed in these fields):
# {
#   "customer_name": str, "route": str, "vehicle_type": str,
#   "num_travelers": int, "children_under_5": int, "base_price": float,
#   "discount_applied": float (percent), "discount_reason": str | None,
#   "status": "confirmed" | "cancelled", "refund_percent": float | None,
#   "departure_date": "YYYY-MM-DD", "departure_time": "HH:MM",
#   "rebooking_fee": float, "prior_bookings": int  (completed trips before this one)
# }

_DEFAULTS = {
    "children_under_5": 0,
    "discount_applied": 0,
    "discount_reason": None,
    "status": "confirmed",
    "refund_percent": None,
    "rebooking_fee": 0,
    "prior_bookings": 0,
}


def _booking(**fields) -> dict:
    return {**_DEFAULTS, **fields}


# The seed data every session and every eval task starts from.
# Mock "now" is 2026-12-09 10:00 (config.NOW), so the departures below are
# 22 h, 44 h, ~5.8 days, 10 h, 69 h and ~11 days away respectively.
BASE_BOOKINGS: dict[str, dict] = {
    "BK-101": _booking(
        customer_name="Shashank", route="Varanasi-Ayodhya", vehicle_type="Tempo Traveller",
        num_travelers=9, base_price=8000, departure_date="2026-12-10", departure_time="08:00",
    ),
    "BK-102": _booking(
        customer_name="Priya Sharma", route="Varanasi-Lucknow", vehicle_type="SUV",
        num_travelers=5, base_price=7500, departure_date="2026-12-11", departure_time="06:00",
        prior_bookings=3,
    ),
    "BK-103": _booking(
        customer_name="Rahul Verma", route="Varanasi-Agra", vehicle_type="Mini Bus",
        num_travelers=14, base_price=26000, departure_date="2026-12-15", departure_time="05:00",
        prior_bookings=2,
    ),
    "BK-104": _booking(
        customer_name="Anjali Gupta", route="Varanasi-Ayodhya", vehicle_type="Sedan",
        num_travelers=3, base_price=4500, departure_date="2026-12-09", departure_time="20:00",
    ),
    "BK-105": _booking(
        customer_name="Vikram Singh", route="Varanasi-Lucknow", vehicle_type="Tempo Traveller",
        num_travelers=7, base_price=10500, departure_date="2026-12-12", departure_time="07:00",
        prior_bookings=1,
    ),
    "BK-106": _booking(
        customer_name="Meera Iyer", route="Varanasi-Agra", vehicle_type="SUV",
        num_travelers=6, base_price=14000, departure_date="2026-12-20", departure_time="06:00",
        prior_bookings=4,
    ),
}

# In-memory "database": booking_id -> record. Mutated in place, never re-bound,
# so every module that did `from agent.state import DB` sees the same object.
DB: dict[str, dict] = copy.deepcopy(BASE_BOOKINGS)


def build_db(overrides: dict[str, dict] | None = None) -> dict[str, dict]:
    """Return seed data with a task's partial `starting_state` merged on top.

    An override for an id not in the seed data creates a new booking (missing fields get defaults).
    """
    db = copy.deepcopy(BASE_BOOKINGS)
    for booking_id, fields in (overrides or {}).items():
        db[booking_id] = {**db.get(booking_id, dict(_DEFAULTS)), **fields}
    return db


def reset_db(overrides: dict[str, dict] | None = None) -> None:
    """Reset DB in place to the seed data plus optional overrides."""
    fresh = build_db(overrides)
    DB.clear()
    DB.update(fresh)


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    booking_id: NotRequired[str]
