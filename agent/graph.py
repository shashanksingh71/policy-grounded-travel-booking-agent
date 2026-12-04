"""The LangGraph wiring: agent node -> (tool calls?) -> tools node -> back to agent, until done.

This is the Part 1 skeleton (node, conditional edge, loop) with an LLM as the node and
real tools in the loop.
"""
from __future__ import annotations

from functools import lru_cache

from langchain_core.messages import SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

import config
from agent.claims import correction_message, unbacked_claims
from agent.llm import bind_tools, get_chat_model, invoke_model
from agent.state import AgentState
from agent.tools import make_tools

BASE_PROMPT = """You are the booking assistant for Archu Travels, a road-travel company based in Varanasi.
The current date and time is {now}.

You can look up and change bookings with your tools. Follow these rules:
- Before acting on a booking, call get_booking to see its current details (travellers, hours until departure, prior bookings, status).
- Only change a booking when the customer asks for it, or asks you to apply whatever they are entitled to.
- When the customer has explicitly asked for an action and the policy allows it, call the action tool in the same turn. Never just say you will do it, and don't ask them to confirm again: their request is the confirmation.
- If the customer asks for something the policy does not allow (a discount, a date change, a bigger refund), do not grant it. Explain why instead.
- A refused refund is not a refused cancellation: if the customer asked to cancel, cancel at the refund percentage the policy allows, even if it is 0%, and tell them what they get back. Only hold off if they say they want to cancel only if they get more back.

Order of work: first make every tool call the request needs and wait for the results; write the reply last.
Your reply may only describe changes a tool result has confirmed. Writing "I've cancelled" or "I've applied"
does not change anything: only the tool call does.

How to write your reply. A customer reads it on their phone, so write like a friendly, competent person at the front desk:
- Open with the outcome in plain words (what the tool results confirm you did, or the answer to their question). Then give the reason in one short, everyday sentence, e.g. "because the trip leaves in less than 24 hours".
- Address the customer by their first name when you know it from the booking.
- Give money as rupee amounts they can check: "You'll get ₹3,750 back, half of the ₹7,500 you paid." Say percentages only alongside the amount.
- After a cancellation with a refund, tell them how and when the money arrives (the cancel tool returns this as refund_payment).
- When the answer is no, be warm and brief: acknowledge their situation in a few words, say why in one sentence, and mention what they can do instead only if the policy offers it. Never invent options, exceptions or goodwill gestures.
- In the reply text, never mention your tools, searches, the database, policy file or section names, or internal field names, and never add a "Rule applied" line. Say "our cancellation policy", not "the under-24-hours rule".
- Keep it short: two to four sentences for most replies. Use a short list only for three or more items, such as a price breakdown or luggage limits. No headings, no tables, and bold at most one key fact.
- Reply in the customer's language: if they write in Hindi or Hinglish, reply in simple Hinglish.
- Finish with one short, relevant next step or question only when it helps; don't end every reply with "anything else?"."""

POLICY_RULES = """
Policy grounding (very important):
- Before answering any question about policy (cancellations, refunds, discounts, pricing, luggage, date changes), call search_policy to retrieve the relevant rule. Never answer a policy question from memory.
- Make each search_policy query about the customer's specific situation, including the facts that decide the rule: hours until departure, a government closure, children under 5, travel dates, number of travellers. If an exception or override could apply (government closures, blackout dates), make sure you have read it before you act.
- For actions (cancelling, applying a discount, changing a date), use the booking tools only after the retrieved policy confirms the action is allowed, and use the exact numbers (percentages, fees) the policy states."""


def _clean(reply):
    if isinstance(reply.content, str) and "</think>" in reply.content:
        # Some reasoning models put their thinking in the reply text; keep only the answer.
        reply.content = reply.content.split("</think>", 1)[1].strip()
    return reply


def system_prompt(has_policy_search: bool) -> str:
    prompt = BASE_PROMPT.format(now=config.NOW.strftime("%A %d %B %Y, %H:%M"))
    return prompt + (POLICY_RULES if has_policy_search else "")


def build_graph(model_name: str | None = None, retriever=None, checkpointer=None):
    """Compile an agent graph.

    model_name: the LLM to use (defaults to config.AGENT_MODEL). Sweeps swap this per run.
    retriever:  a retrieval.pipeline.Retriever. If given, the agent gets the search_policy tool.
    """
    tools = make_tools(retriever)
    model = bind_tools(get_chat_model(model_name), tools)
    system = SystemMessage(system_prompt(has_policy_search=retriever is not None))

    def agent_node(state: AgentState) -> dict:
        # The system prompt goes in front on every call and is never stored in state,
        # so the model can't miss it and it isn't duplicated across turns.
        history = [system, *state["messages"]]
        reply = _clean(invoke_model(model, history))
        # Said-vs-did guard: a reply may not claim a change no tool made. One correction round, then accept.
        if not reply.tool_calls and (claims := unbacked_claims(reply.content, state["messages"])):
            draft = reply.content
            reply = _clean(invoke_model(model, [*history, reply, correction_message(claims)]))
            # local only (never sent to the API): lets evals count corrections and audit each one
            reply.response_metadata["said_vs_did_correction"] = claims
            reply.response_metadata["said_vs_did_rejected_draft"] = draft
        return {"messages": [reply]}

    builder = StateGraph(AgentState)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", ToolNode(tools))
    builder.set_entry_point("agent")
    builder.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    builder.add_edge("tools", "agent")  # loop back after a tool runs
    return builder.compile(checkpointer=checkpointer or MemorySaver())


@lru_cache(maxsize=1)
def get_graph():
    """The default graph used by the CLI and the Streamlit app: AGENT_MODEL plus full retrieval when available."""
    retriever = None
    try:
        from retrieval.pipeline import get_retriever

        retriever = get_retriever()
    except ImportError:
        pass  # Part 2: retrieval doesn't exist yet
    return build_graph(retriever=retriever)


def run_config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": config.RECURSION_LIMIT}
