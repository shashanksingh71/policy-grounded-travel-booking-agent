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
    # regression test: gpt-oss wrote "20 kg" and the v3 harness wrongly failed T14
    assert harness.missing_reply_facts("up to 20 kg and ₹100 per kg", [["20 kg"], ["100"]]) == []
