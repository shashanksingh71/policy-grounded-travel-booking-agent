"""Archu Travels help desk (Part 10).

Two pages: a customer-facing help desk (chat + the bookings it changes, live) and "How it works",
which shows the evaluation results for reviewers.

    uv run streamlit run app.py
"""
from __future__ import annotations

import html
import json
import os
import uuid
from datetime import datetime

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

import config  # noqa: E402

MESSAGE_CAP = int(os.getenv("DEMO_MESSAGE_CAP", "10"))  # protects the free-tier quota on a public deploy
AGENT_AVATAR = ":material/support_agent:"
USER_AVATAR = ":material/person:"
SUGGESTIONS = {
    "Cancel a trip": "Please cancel my Lucknow trip, booking BK-102.",
    "Group discount": "We're a group of 9 on BK-101. Do we get a discount? If so, please apply it.",
    "Change the date": "Can you move BK-106 to 22 December 2026?",
    "Luggage allowance": "How much luggage can each of us bring, and what does extra luggage cost?",
    "Fare to Agra": "How much is a Tempo Traveller from Varanasi to Agra?",
}

st.set_page_config(page_title="Archu Travels · Help desk", page_icon=":material/directions_bus:", layout="wide")

# Streamlit Community Cloud keeps secrets in st.secrets, not .env.
if not os.getenv(config.API_KEY_ENV):
    try:
        os.environ[config.API_KEY_ENV] = st.secrets[config.API_KEY_ENV]
    except Exception:  # noqa: BLE001
        pass

st.html("""<style>
:root { --ink:#1D2422; --muted:#5D6763; --line:#E2DDD4; --accent:#0E6B5E; --accent-soft:#E2EEEB;
        --warn:#8A3B2B; --warn-soft:#F3E6E2; --card:#FFFFFF; }
#MainMenu, footer, [data-testid="stStatusWidget"], [data-testid="stDecoration"] { display:none !important; }
[data-testid="stMainBlockContainer"] { max-width:1180px; padding-top:4.1rem; padding-bottom:2rem; }
h1, h2, h3 { letter-spacing:-0.02em; text-wrap:balance; }
p, li { text-wrap:pretty; }

.brand { display:flex; align-items:center; gap:.7rem; }
.brand-mark { width:38px; height:38px; border-radius:11px; background:var(--accent); color:#fff;
              display:grid; place-items:center; font-weight:650; font-size:.95rem; letter-spacing:-.02em; }
.brand-name { font-weight:650; font-size:1.05rem; letter-spacing:-.01em; line-height:1.2; }
.brand-sub { color:var(--muted); font-size:.82rem; }
.hero { margin:1.1rem 0 .9rem; max-width:40rem; }
.hero h1 { font-size:1.95rem; line-height:1.12; margin:0 0 .45rem; padding:0; font-weight:650; }
.hero p { color:var(--muted); font-size:1rem; margin:0; }

.st-key-chatbox { background:var(--card); border:1px solid var(--line); border-radius:18px; padding:.35rem .6rem; }
[data-testid="stChatMessage"] { background:transparent; padding:.55rem .25rem; }
[data-testid="stChatMessageContent"] p { line-height:1.55; }

.steps { display:flex; flex-wrap:wrap; gap:.35rem; margin:.1rem 0 .55rem; }
.step { font-size:.76rem; color:var(--muted); background:#F3F0EA; border:1px solid var(--line);
        border-radius:6px; padding:.12rem .5rem; font-variant-numeric:tabular-nums; }
.step::before { content:"✓"; color:var(--accent); font-weight:700; margin-right:.35rem; }

.panel-title { font-weight:600; font-size:.95rem; margin:.15rem 0 .1rem; }
.panel-sub { color:var(--muted); font-size:.8rem; margin-bottom:.7rem; }
.trip { background:var(--card); border:1px solid var(--line); border-radius:14px; padding:.8rem .95rem;
        margin-bottom:.6rem; transition:border-color .2s ease, box-shadow .2s ease, transform .2s ease; }
.trip:hover { border-color:#CFC8BB; box-shadow:0 10px 24px -18px rgba(29,36,34,.45); transform:translateY(-1px); }
.trip.is-off { background:#FBFAF8; }
.trip-top { display:flex; justify-content:space-between; align-items:center; font-size:.74rem; color:var(--muted); }
.trip-id { font-family:"Geist Mono", ui-monospace, monospace; letter-spacing:.02em; }
.badge { font-size:.7rem; font-weight:600; padding:.1rem .45rem; border-radius:5px; }
.badge.ok { background:var(--accent-soft); color:var(--accent); }
.badge.off { background:var(--warn-soft); color:var(--warn); }
.trip-route { font-weight:600; font-size:.98rem; margin:.3rem 0 .1rem; letter-spacing:-.01em; }
.trip-meta { font-size:.79rem; color:var(--muted); line-height:1.45; }
.trip-foot { display:flex; justify-content:space-between; align-items:baseline; gap:.5rem; margin-top:.55rem;
             font-variant-numeric:tabular-nums; font-size:.86rem; }
.price { font-weight:600; }
.was { text-decoration:line-through; color:var(--muted); font-weight:400; font-size:.78rem; margin-left:.3rem; }
.off-tag { color:var(--accent); font-weight:600; font-size:.74rem; margin-left:.3rem; }
.note { color:var(--muted); font-size:.76rem; }

.flow { display:grid; grid-template-columns:repeat(4, minmax(0, 1fr)); gap:0; margin:1rem 0 1.4rem;
        border:1px solid var(--line); border-radius:16px; background:var(--card); overflow:hidden; }
.flow div { padding:.9rem 1rem; border-right:1px solid var(--line); }
.flow div:last-child { border-right:0; }
.flow b { display:block; font-size:.92rem; margin-bottom:.2rem; }
.flow span { color:var(--muted); font-size:.82rem; line-height:1.45; display:block; }
.flow i { font-style:normal; color:var(--accent); font-weight:650; font-size:.78rem; }
@media (max-width: 760px) { .flow { grid-template-columns:1fr 1fr; } .flow div:nth-child(2) { border-right:0; }
                            .hero h1 { font-size:1.6rem; } }
</style>""")


# ------------------------------------------------------------------------------------------ helpers
@st.cache_resource(show_spinner="Getting the assistant ready…")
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


def md(text: str) -> str:
    """Markdown-safe text: a bare $ would otherwise start a LaTeX formula."""
    return text.replace("$", r"\$")


def steps_html(steps: list[str]) -> str:
    return '<div class="steps">' + "".join(f'<span class="step">{html.escape(s)}</span>' for s in steps) + "</div>"


def rupees(x: float) -> str:
    return f"₹{x:,.0f}"


def trip_card(bid: str, r: dict) -> str:
    dep = datetime.fromisoformat(f"{r['departure_date']}T{r['departure_time']}")
    hours = (dep - config.NOW).total_seconds() / 3600
    cancelled = r["status"] == "cancelled"
    if cancelled:
        badge = '<span class="badge off">Cancelled</span>'
    elif hours < 0:
        badge = '<span class="badge off">Departed</span>'
    else:
        badge = '<span class="badge ok">Confirmed</span>'
    when = f"{dep:%a} {dep.day} {dep:%b}, {dep:%H:%M}"
    if not cancelled and hours >= 0:
        when += f" · in {round(hours)} h" if hours < 48 else f" · in {round(hours / 24)} days"
    people = f"{r['num_travelers']} travellers"
    if r.get("children_under_5"):
        people += f" (incl. {r['children_under_5']} under 5)"
    price = r["base_price"] * (1 - r["discount_applied"] / 100)
    price_html = f'<span class="price">{rupees(price)}</span>'
    if r["discount_applied"]:
        price_html += (f'<span class="was">{rupees(r["base_price"])}</span>'
                       f'<span class="off-tag">{r["discount_applied"]:g}% off</span>')
    right = ""
    if cancelled:
        pct = r.get("refund_percent") or 0
        right = f"Refund {rupees(price * pct / 100)}" if pct else "No refund"
    elif r.get("rebooking_fee"):
        right = f"Date-change fee {rupees(r['rebooking_fee'])}"
    esc = html.escape
    return (f'<div class="trip{" is-off" if cancelled or hours < 0 else ""}">'
            f'<div class="trip-top"><span><span class="trip-id">{esc(bid)}</span> · {esc(r["customer_name"])}</span>{badge}</div>'
            f'<div class="trip-route">{esc(r["route"].replace("-", " → "))}</div>'
            f'<div class="trip-meta">{esc(when)}<br>{esc(r["vehicle_type"])} · {esc(people)}</div>'
            f'<div class="trip-foot"><span>{price_html}</span><span class="note">{esc(right)}</span></div></div>')


def render_message(item: dict, show_trace: bool) -> None:
    avatar = AGENT_AVATAR if item["role"] == "assistant" else USER_AVATAR
    with st.chat_message(item["role"], avatar=avatar):
        if item.get("steps"):
            st.html(steps_html(item["steps"]))
        st.markdown(md(item["content"]))
        if show_trace and (item.get("trace") or item.get("error")):
            with st.expander("Technical trace"):
                st.code("\n".join(item.get("trace") or []) or "(no tool calls)", language=None, wrap_lines=True)
                if item.get("error"):
                    st.caption(item["error"])


def run_turn(text: str, box) -> None:
    """Send one customer message to the agent, showing live progress, and store the result."""
    from langchain_core.messages import AIMessage
    from langgraph.errors import GraphRecursionError

    from agent.activity import describe_turn, progress_label, raw_trace
    from agent.graph import run_config

    graph = load_graph()
    cfg = run_config(st.session_state.thread_id)
    st.session_state.user_messages += 1
    st.session_state.history.append({"role": "user", "content": text})
    with box:
        render_message({"role": "user", "content": text}, False)
        with st.chat_message("assistant", avatar=AGENT_AVATAR):
            status = st.status("Reading your message…", expanded=False)
            before = len(graph.get_state(cfg).values.get("messages", []))
            try:
                for update in graph.stream({"messages": [("user", text)]}, cfg, stream_mode="updates"):
                    for msg in (update.get("agent") or {}).get("messages", []):
                        for call in getattr(msg, "tool_calls", None) or []:
                            status.update(label=progress_label(call["name"], call["args"]) + "…")
                new = graph.get_state(cfg).values["messages"][before + 1:]
                last = new[-1] if new else None
                reply = last.content if isinstance(last, AIMessage) and isinstance(last.content, str) else ""
                entry = {"role": "assistant", "steps": describe_turn(new), "trace": raw_trace(new),
                         "content": reply or "Sorry, I couldn't finish that. Could you say it another way?"}
            except GraphRecursionError:
                entry = {"role": "assistant", "content": "Sorry, I got stuck working that out. Could you rephrase "
                                                         "your request, or split it into smaller steps?",
                         "error": "recursion limit reached"}
            except Exception as exc:  # noqa: BLE001
                entry = {"role": "assistant", "content": "Sorry, I can't reach our booking system right now. "
                                                         "Please try again in a moment.",
                         "error": f"{type(exc).__name__}: {str(exc)[:300]}"}
    st.session_state.history.append(entry)


# -------------------------------------------------------------------------------------------- pages
def help_desk() -> None:
    from agent.state import DB

    if "thread_id" not in st.session_state:
        new_session()

    head, action = st.columns([4, 1], vertical_alignment="center")
    head.html('<div class="brand"><div class="brand-mark">AT</div><div><div class="brand-name">Archu Travels</div>'
              '<div class="brand-sub">Road trips from Varanasi to Ayodhya, Lucknow and Agra</div></div></div>')
    if action.container(horizontal_alignment="right").button(
            "Start over", icon=":material/restart_alt:", type="tertiary",
            help="Clear the chat and restore the sample bookings"):
        new_session()
        st.rerun()

    st.html('<div class="hero"><h1>How can we help with your trip?</h1>'
            '<p>Cancel or reschedule a booking, check which discounts you qualify for, or ask about fares '
            'and luggage. Every answer follows our published policies.</p></div>')

    chat_col, side_col = st.columns([1.7, 1], gap="large")
    with side_col:
        st.html('<div class="panel-title">Sample bookings</div>'
                f'<div class="panel-sub">Use any booking ID in the chat. In this demo it is '
                f'{config.NOW:%A} {config.NOW.day} {config.NOW:%B %Y}, {config.NOW:%H:%M}.</div>')
        with st.container(height=474, border=False):
            st.html("".join(trip_card(bid, rec) for bid, rec in DB.items()))
        show_trace = st.toggle("Show technical trace", key="show_trace",
                               help="For developers: the raw tool calls behind each answer")

    with chat_col:
        box = st.container(height=480, key="chatbox", autoscroll=True)
        picked = None
        with box:
            if not st.session_state.history:
                with st.chat_message("assistant", avatar=AGENT_AVATAR):
                    st.markdown("Namaste! I'm the Archu Travels assistant. I can cancel or move a booking, apply "
                                "discounts you're eligible for, and answer questions about fares and luggage.\n\n"
                                "Tell me your booking ID (for example **BK-102**) and what you'd like to do.")
                    picked = st.pills("Suggestions", list(SUGGESTIONS), label_visibility="collapsed",
                                      key=f"pick-{st.session_state.thread_id}")
            for item in st.session_state.history:
                render_message(item, show_trace)

        prompt = None
        if not os.getenv(config.API_KEY_ENV):
            st.warning("The assistant isn't connected yet: add NVIDIA_API_KEY to `.env` (local) "
                       "or to the app's Secrets (Streamlit Cloud).", icon=":material/key:")
        elif st.session_state.user_messages >= MESSAGE_CAP:
            st.info(f"This demo allows {MESSAGE_CAP} messages per visit. Press **Start over** to begin again.",
                    icon=":material/hourglass_bottom:")
        else:
            prompt = st.chat_input("Type your message, e.g. “Cancel BK-102”")
            left = MESSAGE_CAP - st.session_state.user_messages
            if left <= 3:
                st.caption(f"{left} message{'s' if left != 1 else ''} left in this demo session.")

    text = prompt or (SUGGESTIONS[picked] if picked else None)
    if text:
        run_turn(text, box)
        st.rerun()  # redraw so the booking cards show what the agent just changed


def how_it_works() -> None:
    from agent.state import DB

    res = config.RESULTS_DIR

    def load(name: str):
        p = res / name
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    st.html('<div class="hero"><h1>How this assistant works</h1>'
            '<p>A LangGraph agent on NVIDIA NIM (Nemotron 3.5 Super) that looks up the written policy before it '
            'acts, then changes the booking itself. It is tested like τ-bench: each task resets the bookings, '
            'runs one customer request, and compares every booking field to the expected result.</p></div>')
    st.html('<div class="flow">'
            '<div><i>1</i><b>Understand</b><span>Reads the request and looks up the booking: travellers, '
            'departure time, past trips.</span></div>'
            '<div><i>2</i><b>Find the rule</b><span>Searches 35 policy sections with contextual embeddings, BM25 '
            'and a reranker.</span></div>'
            '<div><i>3</i><b>Act</b><span>Cancels, rebooks or applies a discount only if the policy allows it, '
            'using the exact figures.</span></div>'
            '<div><i>4</i><b>Reply</b><span>Explains the outcome in plain words, with amounts the customer can '
            'check.</span></div></div>')

    v2 = [load(p.name) for p in sorted(res.glob("heldout-v2--super--v7-run*.json"))]
    dev = load("latest.json")
    abl_v2 = {r["config"]: r for r in (load("retrieval_ablation_heldout_v2.json") or [])}
    c = st.columns(4)
    if v2:
        passed, total = sum(len(s["passed"]) for s in v2), sum(s["n_tasks"] for s in v2)
        c[0].metric("Unseen tasks solved", f"{passed / total:.0%}", f"{passed}/{total} over {len(v2)} runs",
                    delta_color="off", delta_arrow="off", border=True)
        c[3].metric("Avg time per request", f"{sum(s['avg_latency_s'] for s in v2) / len(v2):.1f} s",
                    "NIM free trial", delta_color="off", delta_arrow="off", border=True)
    if dev:
        c[1].metric("Development tasks", f"{dev['pass_rate']:.0%}", f"{len(dev['passed'])}/{dev['n_tasks']}",
                    delta_color="off", delta_arrow="off", border=True)
    if abl_v2:
        full, base = abl_v2["contextual + hybrid + rerank"]["ndcg@3"], abl_v2["plain + vector-only"]["ndcg@3"]
        c[2].metric("Retrieval nDCG@3 (unseen)", f"{full:.3f}", f"{full - base:+.3f} vs vector search", border=True)

    tabs = st.tabs(["Model comparison", "Retrieval", "Regression log", "Live bookings", "Latest dev run"])
    with tabs[0]:
        exp = load("experiments.json")
        if exp:
            st.dataframe(pd.DataFrame([{
                "Model": r["model_label"].split(" [")[0].replace(" (NIM)", ""),
                "Task set": r["model_label"].split("[", 1)[1].rstrip("]") if "[" in r["model_label"] else "",
                "Pass rate": f"{r['pass_rate']:.0%} ({len(r['passed'])}/{r['n_tasks']})",
                "Avg time (s)": round(r["avg_latency_s"], 1),
                "Tokens in / out": f"{r['avg_tokens_in']:,.0f} / {r['avg_tokens_out']:,.0f}"} for r in exp]),
                hide_index=True, width="stretch")
            st.caption("Same tasks and retrieval; only the model changes. Nemotron 3 Ultra (550B) matched Super's "
                       "accuracy at ~7× the latency, so Super is the default. Details: eval/HELDOUT.md.")
        else:
            st.info("No comparison yet. Run `uv run python -m eval.run_experiment`.")
    with tabs[1]:
        sets = {"Dev (tuned on)": "retrieval_ablation.json", "Held-out v1": "retrieval_ablation_heldout.json",
                "Held-out v2": "retrieval_ablation_heldout_v2.json"}
        table = {}
        for label, f in sets.items():
            for r in load(f) or []:
                table.setdefault(r["config"], {})[label] = r["ndcg@3"]
        if table:
            st.dataframe(pd.DataFrame.from_dict(table, orient="index").rename_axis("Retrieval setup (nDCG@3)"),
                         width="stretch")
            st.caption("Scored against hand-labelled policy sections for each task, without the LLM.")
    with tabs[2]:
        log = config.EVAL_DIR / "regression_log.md"
        if log.exists():
            st.markdown(log.read_text(encoding="utf-8").split("\n", 1)[1])
    with tabs[3]:
        st.caption("The in-memory store the agent changes. The evaluation compares exactly these fields "
                   "to each task's expected state.")
        st.dataframe(pd.DataFrame.from_dict(DB, orient="index"), width="stretch")
    with tabs[4]:
        if dev:
            st.caption(f"{dev['model_label']} · {dev['retrieval']} · {dev['timestamp'].replace('T', ' ')}")
            st.dataframe(pd.DataFrame([{"Task": r["id"], "Type": r["category"], "Passed": r["passed"],
                                        "Steps": " → ".join(r["tools"]), "Time (s)": r["latency_s"]}
                                       for r in dev["results"]]), hide_index=True, width="stretch")


page = st.navigation([st.Page(help_desk, title="Help desk", icon=":material/forum:", default=True),
                      st.Page(how_it_works, title="How it works", icon=":material/insights:")],
                     position="top")
page.run()
