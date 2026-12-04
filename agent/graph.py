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
from agent.llm import bind_tools, get_chat_model, invoke_model
from agent.state import AgentState
from agent.tools import make_tools

BASE_PROMPT = """You are the booking assistant for Archu Travels, a road-travel company based in Varanasi.
The current date and time is {now}.

You can look up and change bookings with your tools. Follow these rules:
- Before acting on a booking, call get_booking to see its current details (travellers, hours until departure, prior bookings, status).
- Only change a booking when the customer asks for it, or asks you to apply whatever they are entitled to.
- When the customer has explicitly asked for an action and the policy allows it, call the action tool in the same turn. Never just say you will do it, and don't ask them to confirm again: their request is the confirmation.
- If the customer is not entitled to something, do not call the action tool. Explain why instead.
- Keep replies short and say which rule you applied."""

POLICY_RULES = """
Policy grounding (very important):
- Before answering any question about policy (cancellations, refunds, discounts, pricing, luggage, date changes), call search_policy to retrieve the relevant rule. Never answer a policy question from memory.
- Make each search_policy query about the customer's specific situation, including the facts that decide the rule: hours until departure, a government closure, children under 5, travel dates, number of travellers. If an exception or override could apply (government closures, blackout dates), make sure you have read it before you act.
- For actions (cancelling, applying a discount, changing a date), use the booking tools only after the retrieved policy confirms the action is allowed, and use the exact numbers (percentages, fees) the policy states."""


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
        reply = invoke_model(model, [system, *state["messages"]])
        if isinstance(reply.content, str) and "</think>" in reply.content:
            # Some reasoning models put their thinking in the reply text; keep only the answer.
            reply.content = reply.content.split("</think>", 1)[1].strip()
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
