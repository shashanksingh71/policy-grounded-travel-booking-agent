"""Booking tools: correct DB mutations and readable errors. Needs no API key."""
import pytest

from agent.state import BASE_BOOKINGS, DB, build_db, reset_db
from agent.tools import apply_discount, cancel_booking, change_departure_date, get_booking


@pytest.fixture(autouse=True)
def fresh_db():
    reset_db()
    yield
    reset_db()


def test_get_booking_adds_derived_fields():
    view = get_booking.invoke({"booking_id": "BK-101"})
    assert view["hours_until_departure"] == 22.0  # NOW 2026-12-09 10:00 -> 2026-12-10 08:00
    assert view["price_after_discount"] == 8000
    assert "hours_until_departure" not in DB["BK-101"]  # derived, never stored


def test_unknown_booking_returns_error_not_exception():
    for t, args in [
        (get_booking, {"booking_id": "BK-999"}),
        (apply_discount, {"booking_id": "BK-999", "percent": 10, "reason": "x"}),
        (cancel_booking, {"booking_id": "BK-999", "refund_percent": 0}),
    ]:
        assert "error" in t.invoke(args)


def test_apply_discount_replaces_not_adds():
    apply_discount.invoke({"booking_id": "BK-103", "percent": 5, "reason": "loyalty"})
    apply_discount.invoke({"booking_id": "BK-103", "percent": 10, "reason": "group"})
    assert DB["BK-103"]["discount_applied"] == 10
    assert DB["BK-103"]["discount_reason"] == "group"


def test_cancel_records_refund_and_blocks_second_change():
    out = cancel_booking.invoke({"booking_id": "BK-102", "refund_percent": 50})
    assert DB["BK-102"]["status"] == "cancelled"
    assert DB["BK-102"]["refund_percent"] == 50
    assert out["refund_amount"] == 3750
    assert "error" in apply_discount.invoke({"booking_id": "BK-102", "percent": 5, "reason": "x"})


def test_change_date_validates_input():
    assert "error" in change_departure_date.invoke(
        {"booking_id": "BK-106", "new_date": "20/12/2026", "rebooking_fee": 0}
    )
    change_departure_date.invoke({"booking_id": "BK-106", "new_date": "2026-12-22", "rebooking_fee": 0})
    assert DB["BK-106"]["departure_date"] == "2026-12-22"


def test_build_db_merges_overrides_without_touching_seed():
    db = build_db({"BK-101": {"num_travelers": 6}, "BK-200": {"customer_name": "New"}})
    assert db["BK-101"]["num_travelers"] == 6
    assert db["BK-101"]["route"] == "Varanasi-Ayodhya"
    assert db["BK-200"]["status"] == "confirmed"
    assert BASE_BOOKINGS["BK-101"]["num_travelers"] == 9


def test_moving_into_peak_period_removes_discount():
    # BK-103 departs 15 Dec; 28 Dec is inside 24 Dec - 1 Jan (rebooking.md#new-date-limits)
    DB["BK-103"]["discount_applied"] = 10
    view = change_departure_date.invoke({"booking_id": "BK-103", "new_date": "2026-12-28", "rebooking_fee": 0})
    assert DB["BK-103"]["discount_applied"] == 0
    assert DB["BK-103"]["departure_date"] == "2026-12-28"
    assert "discount_removed" in view


@pytest.mark.parametrize("new_date", ["2026-12-23", "2027-01-02"])
def test_peak_period_boundaries_keep_discount(new_date):
    DB["BK-103"]["discount_applied"] = 10
    view = change_departure_date.invoke({"booking_id": "BK-103", "new_date": new_date, "rebooking_fee": 0})
    assert DB["BK-103"]["discount_applied"] == 10
    assert "discount_removed" not in view


def test_new_year_day_is_peak():
    DB["BK-103"]["discount_applied"] = 5
    change_departure_date.invoke({"booking_id": "BK-103", "new_date": "2027-01-01", "rebooking_fee": 0})
    assert DB["BK-103"]["discount_applied"] == 0


def test_date_change_beyond_90_days_is_refused():
    # BK-106 departs 20 Dec 2026; 90 days later is 20 Mar 2027
    assert "error" not in change_departure_date.invoke(
        {"booking_id": "BK-106", "new_date": "2027-03-20", "rebooking_fee": 0})
    reset_db()
    out = change_departure_date.invoke({"booking_id": "BK-106", "new_date": "2027-03-21", "rebooking_fee": 0})
    assert "error" in out and DB["BK-106"]["departure_date"] == "2026-12-20"


def test_cancel_with_refund_says_how_the_money_is_paid():
    out = cancel_booking.invoke({"booking_id": "BK-103", "refund_percent": 100})
    assert "5 to 7 working days" in out["refund_payment"]  # quoted from policies/cancellation.md
    assert out["refund_amount"] == 26000
    reset_db()
    assert "refund_payment" not in cancel_booking.invoke({"booking_id": "BK-101", "refund_percent": 0})
