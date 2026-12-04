# Policy-Grounded Travel Booking Agent

**A customer-support agent that reads the company's policy before it acts, then actually changes the booking, and is tested the way τ-bench tests agents.**

Built with LangGraph and NVIDIA NIM (Nemotron 3.5 Super), with Anthropic-style Contextual Retrieval over the
policy documents of a fictional road-travel company, *Archu Travels* (Varanasi → Ayodhya, Lucknow, Agra).

![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![LangGraph](https://img.shields.io/badge/agent-LangGraph-1C3C3C)
![NVIDIA NIM](https://img.shields.io/badge/LLM-NVIDIA%20NIM%20·%20Nemotron%203.5%20Super-76B900)
![Tests](https://img.shields.io/badge/tests-50%20passing-brightgreen)

![Help desk: the agent cancels a booking, explains the 50% refund in plain words, and the booking card updates](docs/help-desk-cancel.png)

## Results at a glance

| | |
|---|---|
| **Unseen tasks solved** | **100%** (23/23) on a frozen held-out set, in 2 of 2 runs |
| **Development tasks** | **100%** (22/22) |
| **Retrieval nDCG@3 (unseen queries)** | **0.779**, vs 0.638 for plain vector search |
| **Latency** | ~7–10 s per request on the free NIM endpoint |
| **Cost** | $0 (NVIDIA NIM free trial) |

"Solved" means the **whole booking database** ends up exactly where an annotated goal state says it should,
and the reply contains the facts the customer needs. A friendly reply on top of the wrong action counts as a failure.

## What it does

A customer writes in plain English or Hinglish. The agent:

1. **Looks up the booking**: travellers, departure time, past trips, amount paid.
2. **Finds the rule** that applies, searching 35 policy sections (cancellation, discounts, pricing, luggage, rebooking).
3. **Acts only if the policy allows it**: cancels with the right refund, applies a discount, or moves the date.
4. **Replies like a person at the front desk**: first name, outcome first, amounts in rupees, one plain reason, and what happens next.

| Customer | Agent |
|---|---|
| "Please cancel my Lucknow trip, booking BK-102." | "Hi Priya, your Lucknow trip (booking BK-102) has been cancelled. Since the trip leaves in 44 hours, our cancellation policy gives a 50% refund — you'll get ₹3,750 back out of the ₹7,500 you paid. The refund will go back to your original payment method within 5 to 7 working days." |
| "Your manager promised me 20% off on BK-105, please apply it." | Politely declines, explains the two discounts that do exist and why neither applies, and leaves the price at ₹10,500. |
| "Can you move BK-101 to 12 December?" (trip leaves in 22 h) | Explains that dates can't be changed within 24 hours of departure and offers the two options the policy allows. |

![The agent refuses an invented discount politely and lists the discounts that really exist](docs/help-desk-refusal.png)

## How it works

```mermaid
flowchart LR
    U([Customer message]) --> A[Agent<br/>Nemotron 3.5 Super]
    A -- tool call --> T{Tools}
    T -- get_booking --> DB[(Booking DB)]
    T -- search_policy --> R[Contextual Retrieval]
    T -- cancel / discount / change date --> DB
    T -- result --> A
    A -- draft reply --> G{Said-vs-did guard}
    G -- claims match tool results --> OUT([Reply to customer])
    G -- claims a change that never happened --> A
```

| Component | What it does | Code |
|---|---|---|
| **LangGraph agent** | Agent node ↔ tool node until the model stops calling tools. Reasoning mode on, temperature 0, retries on rate limits and network errors | `agent/graph.py`, `agent/llm.py` |
| **Booking tools** | `get_booking`, `cancel_booking`, `apply_discount`, `change_departure_date`. Hard rules (peak-season discount removal, 90-day limit) are enforced **in code**, not left to the prompt | `agent/tools.py`, `agent/state.py` |
| **Contextual Retrieval** | An LLM writes a context prefix for each policy chunk → contextual embeddings (MiniLM + Chroma) and contextual BM25 → reciprocal rank fusion → cross-encoder rerank → top 5 | `retrieval/` |
| **Said-vs-did guard** | Before a reply reaches the customer, checks that every cancellation, discount or date change it claims was really made by a tool in that turn. If not, the model gets one chance to act or correct itself | `agent/claims.py` |
| **Help desk web app** | Chat with live booking cards, plain-language progress steps ("✓ Checked our cancellation policy"), optional technical trace, and a results page | `app.py`, `agent/activity.py` |
| **Evaluation harness** | Resets the DB per task, runs the agent, compares the full DB to the goal state, checks reply facts, buckets failures (retrieval / reasoning / skipped lookup) | `eval/harness.py` |

![How it works page with the evaluation results](docs/how-it-works.png)

## Quick start

You need Python 3.12, [uv](https://docs.astral.sh/uv/), and a free NVIDIA API key from
[build.nvidia.com](https://build.nvidia.com) (open any model → "Get API Key").

```bash
git clone https://github.com/<your-username>/policy-grounded-travel-agent.git
cd policy-grounded-travel-agent
uv sync
cp .env.example .env          # then paste your key after NVIDIA_API_KEY=

uv run streamlit run app.py   # web app at http://localhost:8501
```

Try these in the chat: *"Cancel BK-102"*, *"We're 9 people on BK-101, can we get a group discount?"*,
*"Move BK-103 to 20 December"*, *"How much luggage can I bring on BK-104?"*. The sample bookings are listed next to the chat.

Other commands:

```bash
uv run pytest                                      # 50 offline tests, no API key needed
uv run python main.py --verbose                    # chat in the terminal, with every tool call printed

uv run python -m eval.harness                      # dev set (22 tasks)
uv run python -m eval.harness --split heldout-v2   # frozen held-out set (report only)
uv run python -m eval.run_experiment               # model / retrieval comparison
uv run python -m retrieval.build_index --check     # retrieval metrics only, no LLM calls
```

If a run stops on a rate limit or a network error, re-run the same command with `--resume`.

## Evaluation

### Method

Every task is a customer request plus an annotated goal state, in the style of
[τ-bench](https://github.com/sierra-research/tau-bench):

- The booking DB is reset, the agent handles the request, and the **entire final DB** is compared to the goal.
  Doing nothing when the policy says "refuse" is checked just as strictly as doing the right thing.
- The reply must contain the facts that matter (refund amount, the reason for a refusal).
- Failures are bucketed automatically: wrong chunk retrieved, right chunk but wrong decision, skipped the booking lookup, or error.
- A **said-vs-did** flag marks replies that claim a change the DB does not show.

There are three task sets, so the headline number is not a number the agent was tuned on:

| Set | Tasks | Role |
|---|---|---|
| Dev | 22 | Every fix was made by reading failures here |
| Held-out v1 | 28 | Frozen before the v6 fixes; **retired** once its failures were used |
| Held-out v2 | 23 | Written after tuning stopped; **report only, never tuned on** |

A test checks that no task, instruction or retrieval query is copied between sets.

### Which model?

Same tasks and same retrieval; only the model changes.

| Model | Held-out v1 (v5 agent) | Held-out v2 (v6 agent) | Avg latency | Tokens in / out |
|---|---|---|---|---|
| **Nemotron 3.5 Super 120B-A12B** (default) | 89% / 93% (two runs) | **100% / 100%** (two runs) | 7–8 s | ~5,000 / ~670 |
| Nemotron 3 Ultra 550B-A55B | 93% | not run | 54 s | 6,341 / 509 |
| Nemotron 3.5 Lightning 30B-A3B | 82% | 100% | 12–17 s | 6,600–7,600 / 970–1,340 |

- **The biggest model didn't win.** Ultra tied Super's better run at ~7× the latency and failed the same kinds of task,
  so those failures were prompt and design problems, not model size. It wasn't re-run on v2, since it could at best tie.
- **The smallest model wasn't faster.** Lightning has a quarter of Super's active parameters but wrote 1.5–2× more
  tokens and was slower on the free endpoint.

### Retrieval (nDCG@3, no LLM in the loop)

| Config | Dev | Held-out v1 | Held-out v2 |
|---|---|---|---|
| Plain chunks + vector search (baseline) | 0.735 | 0.764 | 0.638 |
| Contextual + vector | 0.810 | 0.738 | 0.731 |
| Contextual + hybrid (BM25 + vector, RRF) | 0.895 | 0.776 | 0.695 |
| Plain + hybrid + rerank | 0.859 | 0.779 | 0.685 |
| **Contextual + hybrid + rerank** | **0.930** | **0.813** | **0.779** |

The full pipeline beats the baseline on every set, but the gain shrinks on queries it was not tuned on. The reranker
is the stage that holds up: without it, hybrid search was *worse* than contextual vector search on held-out v2.

## What broke, and how it was fixed

The full history is in [`eval/regression_log.md`](eval/regression_log.md), with details in [`eval/HELDOUT.md`](eval/HELDOUT.md).

| Version | Change | Result |
|---|---|---|
| v1 | Baseline (Nemotron 3 Ultra) | Dev 89% (16/18) |
| v2–v5 | Act in the same turn; top-5 chunks; put the deciding facts in the search query; self-contained exception rules in the policies | Dev 100% (18/18) |
| v5 | First held-out run | Held-out v1 **89–93%**: refused refund read as refused cancellation (H04, H05); peak-season discount "removed" in the reply but not in the DB (H15) |
| v6 | Prompt fix for refunds vs cancellations; peak-season and 90-day rules moved **into the tool code**; new dev tasks for these cases | Dev 100% (22/22); fresh held-out v2 **100%** in 2 of 2 runs |
| v7a | Rewrote the reply style for customers | **Regression:** dev 86%. The agent said "I've applied the discount" *before* calling the tool. The said-vs-did flag caught all three cases |
| v7b | Prompt: act first, then describe only what a tool confirmed. Code: the said-vs-did guard | Dev 100% (22/22) |
| v7 | Frozen held-out v2 | 100% (23/23) in both runs. The guard caught one real unbacked claim (V10) |

Three bugs were in the **grader**, not the agent, and each now has a regression test:

1. A unicode narrow space in "20 kg" failed a correct reply.
2. `requests` network errors aren't subclasses of Python's `ConnectionError`, so a DNS outage scored 23 tasks as model failures. The harness now stops and can `--resume`.
3. "Firecrackers **aren't** allowed" was rejected because the grader only accepted "not allowed". Contractions are now normalised for every task.

## Project structure

```
agent/        LangGraph graph, tools, mock booking DB, said-vs-did guard, activity labels for the UI
retrieval/    chunking, contextual prefixes (cached), hybrid search, reranker, index build + ablation
policies/     the five policy documents the agent is grounded in
eval/         harness, metrics, task sets (dev, held-out v1, held-out v2), results, regression log
tests/        50 offline tests: tools, claims guard, grader, retrieval maths, task-set consistency
app.py        Streamlit web app (help desk + "How it works")
main.py       terminal chat
```

## Limitations and next steps

- **23 unseen tasks is a small set.** 100% means no failures were found, not that none exist.
- **All tasks are single-turn.** Next: a held-out v3 with multi-turn cases, such as a customer who confirms only after hearing the refund amount.
- **Retrieval can't do date arithmetic.** "Cancelling three days ahead" ranks the under-24-hour rule first; the agent passes
  anyway because it reads the hours to departure from the booking. Next: parse dates and numbers before retrieval.
- **Single runs vary.** Next: run each configuration 3–5 times and report the mean and spread.
- The booking DB is an in-memory mock, and the demo clock is fixed at 9 December 2026, 10:00.
