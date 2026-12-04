"""Part 10: Streamlit demo. Chat with the agent, watch its tool calls, and see the eval results.

    uv run streamlit run app.py
"""
from __future__ import annotations

import json
import os
import uuid

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

import config  # noqa: E402

MESSAGE_CAP = int(os.getenv("DEMO_MESSAGE_CAP", "10"))  # protects your free-tier quota on a public deploy

st.set_page_config(page_title="Archu Travels Booking Assistant", page_icon="🚐", layout="wide")
st.title("Archu Travels Booking Assistant (demo)")
st.caption(f"Policy-grounded LangGraph agent · {config.MODEL_LABELS.get(config.AGENT_MODEL, config.AGENT_MODEL)} · "
           f"contextual hybrid retrieval + rerank · mock time {config.NOW:%d %b %Y %H:%M}. "
           "Bookings live in an in-memory mock store and reset when you press Reset.")

# Streamlit Community Cloud keeps secrets in st.secrets, not .env.
if not os.getenv(config.API_KEY_ENV):
    try:
        os.environ[config.API_KEY_ENV] = st.secrets[config.API_KEY_ENV]
    except Exception:  # noqa: BLE001
        pass


@st.cache_resource(show_spinner="Loading retrieval models and building the index…")
def load_graph():
    from agent.graph import get_graph
    from agent.state import reset_db

    reset_db()
    return get_graph()


def new_session() -> None:
    from agent.state import reset_db

    reset_db()
    st.session_state.thread_id = f"demo-{uuid.uuid4().hex[:8]}"
    st.session_state.history = []
    st.session_state.user_messages = 0


if "thread_id" not in st.session_state:
    new_session()

chat_tab, bookings_tab, results_tab = st.tabs(["💬 Chat", "📋 Bookings", "📊 Results"])

with chat_tab:
    col1, col2 = st.columns([4, 1])
    col1.markdown("Try: *“We're a group of 9 on BK-101, apply whatever discount we're entitled to.”* · "
                  "*“Cancel BK-102.”* · *“What's the luggage allowance?”*")
    if col2.button("🔄 Reset conversation & bookings"):
        new_session()
        st.rerun()

    for item in st.session_state.history:
        with st.chat_message(item["role"]):
            for call in item.get("tools", []):
                st.markdown(f"🔧 called `{call}`")
            st.write(item["content"])

    if not os.getenv(config.API_KEY_ENV):
        st.error(f"{config.API_KEY_ENV} is not set. Add it to .env (local) or to the app's Secrets (Streamlit Cloud).")
    elif st.session_state.user_messages >= MESSAGE_CAP:
        st.info(f"Demo limit of {MESSAGE_CAP} messages per session reached. Press Reset to start again.")
    elif user_input := st.chat_input("Ask about a booking or a policy…"):
        from langchain_core.messages import AIMessage

        from agent.graph import run_config

        graph = load_graph()
        st.session_state.user_messages += 1
        st.session_state.history.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.write(user_input)

        cfg = run_config(st.session_state.thread_id)
        before = len(graph.get_state(cfg).values.get("messages", []))
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                try:
                    result = graph.invoke({"messages": [("user", user_input)]}, cfg)
                    new_msgs = result["messages"][before + 1:]  # only this turn's messages, not the whole history
                    tools = [f"{c['name']}({json.dumps(c['args'], ensure_ascii=False)})"
                             for m in new_msgs if isinstance(m, AIMessage) for c in m.tool_calls]
                    reply = result["messages"][-1].content
                except Exception as exc:  # noqa: BLE001
                    tools, reply = [], f"⚠️ Error from the model provider: {exc}"
            for call in tools:
                st.markdown(f"🔧 called `{call}`")
            st.write(reply)
        st.session_state.history.append({"role": "assistant", "content": reply, "tools": tools})

with bookings_tab:
    from agent.state import DB

    st.subheader("Mock booking database (live)")
    st.caption("This updates as the agent acts. The eval harness checks exactly this state against each task's goal.")
    st.dataframe(pd.DataFrame.from_dict(DB, orient="index"), width="stretch")

with results_tab:
    res = config.RESULTS_DIR
    latest = res / "latest.json"
    st.subheader("Task completion & retrieval metrics (latest harness run)")
    if latest.exists():
        s = json.loads(latest.read_text(encoding="utf-8"))
        m = s["retrieval_metrics"]
        c = st.columns(5)
        c[0].metric("Task pass rate", f"{s['pass_rate']:.0%}", f"{len(s['passed'])}/{s['n_tasks']} tasks", delta_color="off")
        c[1].metric("nDCG@3", f"{m['ndcg@3']:.3f}")
        c[2].metric("MRR", f"{m['mrr']:.3f}")
        c[3].metric("Recall@3", f"{m['recall@3']:.3f}")
        c[4].metric("Avg latency", f"{s['avg_latency_s']:.1f}s")
        st.caption(f"{s['model_label']} + {s['retrieval']} · run {s['timestamp']}")
        st.dataframe(pd.DataFrame([{k: r[k] for k in ("id", "category", "passed", "bucket", "tools", "latency_s")}
                                   for r in s["results"]]), width="stretch", hide_index=True)
    else:
        st.info("No results yet. Run `uv run python -m eval.harness`.")

    exp = res / "experiments.json"
    st.subheader("Model / retrieval comparison (Part 7)")
    if exp.exists():
        rows = json.loads(exp.read_text(encoding="utf-8"))
        st.dataframe(pd.DataFrame([{
            "config": f"{r['model_label']} + {r['retrieval']}", "pass rate": f"{r['pass_rate']:.0%}",
            "nDCG@3": r["retrieval_metrics"]["ndcg@3"], "avg latency (s)": round(r["avg_latency_s"], 1),
            "avg tokens in": round(r["avg_tokens_in"]), "list-price $/task": r["avg_list_price_cost_usd"],
            "complete": r["complete"]} for r in rows]), width="stretch", hide_index=True)
    else:
        st.info("No sweep yet. Run `uv run python -m eval.run_experiment`.")

    abl = res / "retrieval_ablation.json"
    if abl.exists():
        st.subheader("Retrieval-only ablation (no LLM)")
        st.dataframe(pd.DataFrame(json.loads(abl.read_text(encoding="utf-8"))), width="stretch", hide_index=True)

    log = config.EVAL_DIR / "regression_log.md"
    st.subheader("Regression log (Part 8)")
    if log.exists():
        st.markdown(log.read_text(encoding="utf-8").split("\n", 1)[1])
