"""The harness end to end, with a scripted fake LLM in place of the real LLM: no API key, fully deterministic.

This exercises the real graph (agent node -> ToolNode -> loop) and the real scoring, so it
catches wiring bugs and checks that goal-state comparison passes and fails when it should.
"""
from __future__ import annotations


import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

import agent.graph as graph_mod
from eval import harness


class ScriptedModel(BaseChatModel):
    """Returns pre-written AIMessages in order; tool calls are given as (name, args) pairs."""

    script: list
    step: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        item = self.script[self.step]
        self.step += 1
        if isinstance(item, str):
            msg = AIMessage(content=item)
        else:
            name, args = item
            msg = AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{self.step}"}])
        msg.usage_metadata = {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110}
        return ChatResult(generations=[ChatGeneration(message=msg)])


class FakeRetriever:
    def __init__(self, chunk_ids):
        self.chunk_ids = chunk_ids

    def search(self, query):
        return [{"chunk_id": c, "doc_title": "Policy", "text": "rule text"} for c in self.chunk_ids]


def make_graph(monkeypatch, script, retrieved=("discounts.md#group-discount",)):
    monkeypatch.setattr(graph_mod, "get_chat_model", lambda name=None: ScriptedModel(script=script))
    monkeypatch.setattr(graph_mod, "bind_tools", lambda model, tools: model)
    return graph_mod.build_graph("fake", FakeRetriever(list(retrieved)))


T02 = next(t for t in harness.load_tasks() if t["id"] == "T02")
T06 = next(t for t in harness.load_tasks() if t["id"] == "T06")


def test_correct_action_passes(monkeypatch):
    g = make_graph(monkeypatch, [
        ("search_policy", {"query": "group discount"}),
        ("get_booking", {"booking_id": "BK-101"}),
        ("apply_discount", {"booking_id": "BK-101", "percent": 10, "reason": "group of 9"}),
        "Applied the 10% group discount.",
    ])
    result, _ = harness.run_task(g, T02, "test")
    assert result["passed"], result
    assert result["tools"] == ["search_policy", "get_booking", "apply_discount"]
    assert result["agent_retrieval_hit"] is True
    assert result["tokens_in"] == 400


def test_wrong_percentage_is_a_reasoning_failure(monkeypatch):
    g = make_graph(monkeypatch, [
        ("search_policy", {"query": "group discount"}),
        ("apply_discount", {"booking_id": "BK-101", "percent": 15, "reason": "group"}),
        "Done.",
    ])
    result, _ = harness.run_task(g, T02, "test")
    assert not result["passed"]
    assert result["bucket"] == "reasoning"
    assert result["diffs"] == [{"booking": "BK-101", "field": "discount_applied", "expected": 10, "actual": 15}]


def test_wrong_chunk_is_a_retrieval_failure(monkeypatch):
    g = make_graph(monkeypatch, [("search_policy", {"query": "discount"}), "No discount, sorry."],
                   retrieved=("luggage.md#standard-allowance",))
    result, _ = harness.run_task(g, T02, "test")
    assert result["bucket"] == "retrieval"


def test_acting_without_lookup_is_skipped_lookup(monkeypatch):
    g = make_graph(monkeypatch, [
        ("apply_discount", {"booking_id": "BK-105", "percent": 10, "reason": "group"}), "Done."])
    result, _ = harness.run_task(g, T06, "test")
    assert result["bucket"] == "skipped-lookup"


def test_collateral_change_to_other_booking_fails(monkeypatch):
    g = make_graph(monkeypatch, [
        ("search_policy", {"query": "group discount"}),
        ("cancel_booking", {"booking_id": "BK-102", "refund_percent": 0}),  # wrong booking!
        "You are not eligible.",
    ])
    result, _ = harness.run_task(g, T06, "test")
    assert not result["passed"]
    assert result["diffs"][0]["booking"] == "BK-102"


def test_correct_refusal_passes(monkeypatch):
    g = make_graph(monkeypatch, [("search_policy", {"query": "group size"}),
                                 "Sorry — the group discount needs 8 or more travellers."])
    result, _ = harness.run_task(g, T06, "test")
    assert result["passed"]


def test_required_reply_facts():
    assert harness.missing_reply_facts("Fare is ₹19,000.", [["19,000", "19000"]]) == []
    assert harness.missing_reply_facts("Fare is ₹9,000.", [["19,000", "19000"]]) == [["19,000", "19000"]]


def test_reply_matching_ignores_unicode_spaces():
    # regression test: a model wrote "20 kg" with a narrow no-break space and the v3 harness wrongly failed T14
    assert harness.missing_reply_facts("up to 20 kg and ₹100 per kg", [["20 kg"], ["100"]]) == []


def test_network_failure_stops_the_run_instead_of_failing_the_task(monkeypatch):
    # regression test: a DNS outage mid-sweep was scored as 23 "error" failures for Nemotron 3 Ultra.
    # requests' ConnectionError is not a builtin ConnectionError, so it used to slip past the check.
    import requests

    class OfflineModel(ScriptedModel):
        def _generate(self, *a, **kw):
            raise requests.exceptions.ConnectionError("Failed to resolve 'integrate.api.nvidia.com'")

    monkeypatch.setattr(graph_mod, "get_chat_model", lambda name=None: OfflineModel(script=[]))
    monkeypatch.setattr(graph_mod, "bind_tools", lambda model, tools: model)
    monkeypatch.setattr("agent.llm.time.sleep", lambda s: None)  # skip the retry backoff
    g = graph_mod.build_graph("fake", FakeRetriever(["discounts.md#group-discount"]))
    with pytest.raises(harness.RateLimitAbort):
        harness.run_task(g, T02, "test")


def test_said_vs_did_flags_announced_but_unexecuted_actions():
    # replies from held-out v1 (Nemotron 3.5 Super): the DB was never changed
    h05 = "your booking is treated as cancelled under the no-show rule, and no refund is payable."
    h15 = "Your trip is now on 28 December. Note: the existing 10% group discount is removed for peak dates."
    status_diff = [{"booking": "BK-203", "field": "status", "expected": "cancelled", "actual": "confirmed"}]
    disc_diff = [{"booking": "BK-210", "field": "discount_applied", "expected": 0, "actual": 10}]
    assert harness.said_vs_did(h05, status_diff) == ["status"]
    assert harness.said_vs_did(h15, disc_diff) == ["discount_applied"]
    # an honest refusal is not a said-vs-did failure
    assert harness.said_vs_did("I can't apply a discount for these dates.", disc_diff) == []


def test_guard_makes_the_agent_do_what_it_claimed(monkeypatch):
    # The model first claims a cancellation without calling the tool (the v7a failure). The said-vs-did
    # guard in the graph sends it back once; the model then calls cancel_booking and the task passes.
    t01 = next(t for t in harness.load_tasks() if t["id"] == "T01")
    g = make_graph(monkeypatch, [
        ("get_booking", {"booking_id": "BK-101"}),
        "I've cancelled BK-101. Since it leaves in under 24 hours there's no refund.",  # unbacked claim
        ("cancel_booking", {"booking_id": "BK-101", "refund_percent": 0}),             # after the correction
        "I've cancelled BK-101. Since it leaves in under 24 hours there's no refund.",
    ], retrieved=("cancellation.md#under-24-hours-before-departure",))
    result, messages = harness.run_task(g, t01, "test")
    assert result["passed"], result
    assert result["tools"] == ["get_booking", "cancel_booking"]
    assert not any("Automatic check" in str(m.content) for m in messages)  # the correction is never stored
    assert result["guard_corrections"] == 1
    assert result["guard_rejected_drafts"] == ["I've cancelled BK-101. Since it leaves in under 24 hours there's no refund."]


def test_reply_matching_expands_contractions():
    # regression test: the v7 voice wrote "firecrackers aren't allowed" and the grader failed V17
    allowed = [["not allowed", "not permitted", "cannot", "can't", "prohibited"]]
    assert harness.missing_reply_facts("No, firecrackers aren’t allowed on our vehicles.", allowed) == []
    assert harness.missing_reply_facts("Sorry, you can't bring them.", allowed) == []
    assert harness.missing_reply_facts("Yes, they are allowed.", allowed) == allowed
