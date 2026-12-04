"""Talk to the agent in your terminal (the guide's checkpoint before Part 6).

    uv run python main.py            # chat
    uv run python main.py --verbose  # also print every tool call and tool result
"""
from __future__ import annotations

import argparse
import uuid

from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import AIMessage, ToolMessage  # noqa: E402

from agent.graph import get_graph, run_config  # noqa: E402
from agent.state import DB, reset_db  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Archu Travels booking assistant (CLI)")
    parser.add_argument("--verbose", "-v", action="store_true", help="print tool calls and results")
    args = parser.parse_args()

    graph = get_graph()
    reset_db()
    config = run_config(f"cli-{uuid.uuid4().hex[:8]}")
    print("Archu Travels Booking Assistant. Commands: 'quit', 'db' (show bookings), 'reset'.\n")
    print("Try: 'What's the cancellation policy for BK-101?' or 'We're a group of 9 on BK-101, apply our discount'\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_input:
            continue
        if user_input.lower() in {"quit", "exit"}:
            break
        if user_input.lower() == "db":
            for bid, rec in DB.items():
                print(f"  {bid}: {rec}")
            print()
            continue
        if user_input.lower() == "reset":
            reset_db()
            config = run_config(f"cli-{uuid.uuid4().hex[:8]}")
            print("  (bookings and conversation reset)\n")
            continue

        before = len(graph.get_state(config).values.get("messages", []))
        result = graph.invoke({"messages": [("user", user_input)]}, config)
        for msg in result["messages"][before + 1 :]:
            if isinstance(msg, AIMessage) and msg.tool_calls:
                for call in msg.tool_calls:
                    print(f"  🔧 {call['name']}({call['args']})")
            elif isinstance(msg, ToolMessage) and args.verbose:
                print(f"  ↳ {msg.content[:500]}")
        print(f"Agent: {result['messages'][-1].content}\n")


if __name__ == "__main__":
    main()
