"""Said-vs-did guard: replies that claim a booking change no tool call made."""
import json

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent.claims import unbacked_claims

# Real replies from the v7a run, where no action tool had been called (dev T02, T08, T19)
T02 = ("Yes, Shashank — your group of 9 qualifies for a 10% group discount. I've applied a 10% discount to "
       "booking BK-101. That takes ₹800 off the ₹8,000 base fare.")
T08 = "Rahul, only the higher one applies. I’ve applied a 10% group discount to BK-103."
T19 = "I'm sorry to hear your mother is unwell, Shashank. I've cancelled your booking BK-101 for tomorrow."


def turn(*tools, error=False):
    msgs = [HumanMessage("hi")]
    for i, name in enumerate(tools):
        msgs.append(AIMessage("", tool_calls=[{"name": name, "args": {}, "id": f"c{i}"}]))
        msgs.append(ToolMessage(json.dumps({"error": "nope"} if error else {"ok": 1}), tool_call_id=f"c{i}", name=name))
    return msgs


def test_real_unbacked_replies_are_caught():
    looked_up = turn("get_booking", "search_policy")
    assert unbacked_claims(T02, looked_up) == ["changed the discount"]
    assert unbacked_claims(T08, looked_up) == ["changed the discount"]  # curly apostrophe
    assert unbacked_claims(T19, looked_up) == ["cancelled the booking"]


def test_backed_claims_pass():
    assert unbacked_claims(T02, turn("get_booking", "apply_discount")) == []
    assert unbacked_claims(T19, turn("cancel_booking")) == []
    moved = "Done, Pooja. Your trip has been moved to 28 December, and I've removed the 10% discount."
    assert unbacked_claims(moved, turn("change_departure_date")) == []


def test_failed_tool_call_does_not_back_a_claim():
    assert unbacked_claims(T19, turn("cancel_booking", error=True)) == ["cancelled the booking"]


def test_refusals_and_questions_are_not_claims():
    for reply in [
        "Sorry, Vikram, I can't apply the group discount: it needs 8 or more paying travellers.",
        "If you cancelled BK-103 now, you'd get the full ₹26,000 back.",
        "Your booking has not been cancelled. Would you still like me to cancel it?",
        "Date changes aren't possible less than 24 hours before departure.",
    ]:
        assert unbacked_claims(reply, turn("get_booking")) == [], reply


def test_only_this_turn_counts():
    # a cancellation in an earlier turn does not back a new claim after the customer's next message
    msgs = turn("cancel_booking") + [AIMessage("Done."), HumanMessage("and BK-102 too")]
    assert unbacked_claims("I've cancelled BK-102 as well.", msgs) == ["cancelled the booking"]
