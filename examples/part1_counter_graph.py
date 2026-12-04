"""Part 1: LangGraph with no LLM, to show state moving through nodes and a conditional edge.

    uv run python examples/part1_counter_graph.py   ->  {'count': 3}

A real agent has the same shape: the node runs, then a routing function decides whether to
loop back (call a tool) or stop.
"""
from typing import TypedDict

from langgraph.graph import END, StateGraph


class State(TypedDict):
    count: int


def increment(state: State) -> State:
    return {"count": state["count"] + 1}


def should_continue(state: State) -> str:
    return "increment" if state["count"] < 3 else END


builder = StateGraph(State)
builder.add_node("increment", increment)
builder.set_entry_point("increment")
builder.add_conditional_edges("increment", should_continue, {"increment": "increment", END: END})

graph = builder.compile()

if __name__ == "__main__":
    print(graph.invoke({"count": 0}))  # {'count': 3}
