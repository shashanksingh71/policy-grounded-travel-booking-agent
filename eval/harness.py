"""Part 6: τ-bench-style task-completion harness, plus retrieval metrics and failure bucketing.

    uv run python -m eval.harness                       # default model, full retrieval, all tasks
    uv run python -m eval.harness --tasks T01,T05       # a subset
    uv run python -m eval.harness --model llama-3.1-8b-instant --retrieval no-rerank
    uv run python -m eval.harness --log "v2: tightened system prompt"   # append to regression_log.md
    uv run python -m eval.harness --resume              # continue a run a rate limit interrupted

Task completion: for each task, reset the mock DB to the seed data plus the task's starting_state,
run the agent on the instruction, then compare the whole DB to the expected DB (seed + starting
state + goal_state). Any difference fails the task, including a change to a booking the task never
mentioned. Info-only tasks can also list facts their reply must contain (required_in_reply).

Retrieval: precision/recall/MRR/nDCG@3 for each task's policy_query, plus how often the agent's own
search_policy calls actually surfaced a labelled chunk. Failures are bucketed (Part 8):
  retrieval  – the agent searched, but no labelled chunk came back
  reasoning  – the right chunk came back (or no search was needed), but the action/reply was wrong
  skipped-lookup – the agent acted on a policy question without calling search_policy
  error      – a malformed tool call, recursion limit or similar
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import traceback
import uuid
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so `python eval/harness.py` also works

import config  # noqa: E402
from agent.state import DB, build_db, reset_db  # noqa: E402
from eval.metrics import evaluate_retrieval  # noqa: E402
from retrieval.pipeline import FULL, NO_CONTEXT, NO_RERANK, VECTOR_ONLY  # noqa: E402

RETRIEVAL_CONFIGS = {"full": FULL, "no-rerank": NO_RERANK, "vector-only": VECTOR_ONLY, "no-context": NO_CONTEXT}

TASKS_FILE = config.EVAL_DIR / "tasks.json"
RUNS_DIR = config.RESULTS_DIR / "runs"
TRANSCRIPTS_DIR = config.RESULTS_DIR / "transcripts"
REGRESSION_LOG = config.EVAL_DIR / "regression_log.md"
PRICING_FILE = config.EVAL_DIR / "pricing.json"

IGNORED_FIELDS = {"discount_reason"}  # free text the agent writes; anything is acceptable
CHUNK_ID_RE = re.compile(r"\[([\w.\-]+\.md#[\w\-]+)\]")


class RateLimitAbort(RuntimeError):
    """Raised when the provider keeps refusing after the SDK's retries (e.g. a daily quota)."""


# ---------------------------------------------------------------------------------- tasks / state
def load_tasks(ids: list[str] | None = None) -> list[dict]:
    tasks = json.loads(TASKS_FILE.read_text(encoding="utf-8"))
    if ids:
        wanted = {i.strip().upper() for i in ids}
        tasks = [t for t in tasks if t["id"] in wanted]
    return tasks


def expected_db(task: dict) -> dict[str, dict]:
    db = build_db(task["starting_state"])
    for booking_id, fields in task["goal_state"].items():
        db[booking_id].update(fields)
    return db


def diff_db(actual: dict, expected: dict) -> list[dict]:
    diffs = []
    for bid in sorted(set(actual) | set(expected)):
        a, e = actual.get(bid, {}), expected.get(bid, {})
        for field in sorted((set(a) | set(e)) - IGNORED_FIELDS):
            if a.get(field) != e.get(field):
                diffs.append({"booking": bid, "field": field, "expected": e.get(field), "actual": a.get(field)})
    return diffs


def missing_reply_facts(reply: str, required: list[list[str]] | None) -> list[list[str]]:
    """required_in_reply is a list of groups; a group passes if any of its strings is in the reply."""
    text = normalize_text(reply)
    return [group for group in (required or []) if not any(normalize_text(s) in text for s in group)]


_UNICODE_FIXES = str.maketrans({" ": " ", " ": " ", " ": " ", " ": " ",
                                "‐": "-", "‑": "-", "–": "-", "−": "-"})


def normalize_text(text: str) -> str:
    """Lowercase and map unicode spaces/hyphens to ASCII. Models often write "20 kg" (narrow no-break space)."""
    return " ".join(text.translate(_UNICODE_FIXES).lower().split())


# --------------------------------------------------------------------------------- trace analysis
def analyse_messages(messages: list) -> dict:
    from langchain_core.messages import AIMessage, ToolMessage

    calls, retrieved, tokens_in, tokens_out = [], [], 0, 0
    for m in messages:
        if isinstance(m, AIMessage):
            usage = m.usage_metadata or {}
            tokens_in += usage.get("input_tokens", 0)
            tokens_out += usage.get("output_tokens", 0)
            calls += [{"name": c["name"], "args": c["args"]} for c in m.tool_calls]
        elif isinstance(m, ToolMessage) and m.name == "search_policy":
            retrieved += CHUNK_ID_RE.findall(str(m.content))
    reply = ""
    for m in reversed(messages):
        if isinstance(m, AIMessage) and not m.tool_calls:
            reply = m.content if isinstance(m.content, str) else str(m.content)
            break
    return {"tool_calls": calls, "retrieved": retrieved, "tokens_in": tokens_in,
            "tokens_out": tokens_out, "reply": reply}


def classify_failure(task: dict, trace: dict) -> str:
    relevant = set(task.get("relevant_policy_chunks") or [])
    if not relevant:
        return "reasoning"
    if not any(c["name"] == "search_policy" for c in trace["tool_calls"]):
        return "skipped-lookup"
    if not relevant & set(trace["retrieved"]):
        return "retrieval"
    return "reasoning"


def format_transcript(task: dict, messages: list, result: dict) -> str:
    lines = [f"Task {task['id']} ({task['category']}): {task['instruction']}",
             f"Notes: {task.get('notes', '')}", f"Relevant chunks: {task['relevant_policy_chunks']}",
             f"Result: {'PASS' if result['passed'] else 'FAIL'}  bucket={result.get('bucket')}", ""]
    for m in messages:
        role = type(m).__name__.replace("Message", "")
        if getattr(m, "tool_calls", None):
            for c in m.tool_calls:
                lines.append(f"[{role} → tool] {c['name']}({json.dumps(c['args'], ensure_ascii=False)})")
        if m.content:
            lines.append(f"[{role}{' ' + m.name if getattr(m, 'name', None) else ''}] {m.content}")
    lines += ["", "DB diffs (expected vs actual):", json.dumps(result["diffs"], indent=2, ensure_ascii=False)]
    if result["missing_reply_facts"]:
        lines.append(f"Reply was missing: {result['missing_reply_facts']}")
    return "\n".join(lines)


# ------------------------------------------------------------------------------------- running
def _is_rate_limit(exc: Exception) -> bool:
    name = type(exc).__name__.lower()
    return "ratelimit" in name or "429" in str(exc)[:200] or "rate limit" in str(exc).lower()[:300]


def run_task(graph, task: dict, run_name: str) -> tuple[dict, list]:
    from langgraph.errors import GraphRecursionError

    from agent.graph import run_config

    reset_db(task["starting_state"])
    cfg = run_config(f"{run_name}-{task['id']}-{uuid.uuid4().hex[:6]}")
    start = time.perf_counter()
    error = None
    try:
        graph.invoke({"messages": [("user", task["instruction"])]}, cfg)
    except GraphRecursionError:
        error = "recursion-limit"
    except Exception as exc:  # noqa: BLE001 — any API/tool failure is a task failure, except rate limits
        if _is_rate_limit(exc):
            raise RateLimitAbort(str(exc)[:300]) from exc
        error = f"{type(exc).__name__}: {str(exc)[:300]}"
    latency = time.perf_counter() - start

    messages = graph.get_state(cfg).values.get("messages", [])
    trace = analyse_messages(messages)
    diffs = diff_db(DB, expected_db(task))
    missing = missing_reply_facts(trace["reply"], task.get("required_in_reply"))
    passed = error is None and not diffs and not missing
    relevant = set(task.get("relevant_policy_chunks") or [])
    result = {
        "id": task["id"], "category": task["category"], "passed": passed,
        "bucket": None if passed else ("error" if error else classify_failure(task, trace)),
        "error": error, "diffs": diffs, "missing_reply_facts": missing,
        "tools": [c["name"] for c in trace["tool_calls"]], "tool_calls": trace["tool_calls"],
        "agent_retrieved": trace["retrieved"],
        "agent_retrieval_hit": (bool(relevant & set(trace["retrieved"])) if relevant else None),
        "latency_s": round(latency, 2), "tokens_in": trace["tokens_in"], "tokens_out": trace["tokens_out"],
        "reply": trace["reply"],
    }
    return result, messages


def load_pricing() -> dict:
    return json.loads(PRICING_FILE.read_text(encoding="utf-8")) if PRICING_FILE.exists() else {}


def task_cost(model: str, tokens_in: int, tokens_out: int, pricing: dict) -> float | None:
    p = pricing.get("models", {}).get(model)
    if not p:
        return None
    return tokens_in / 1e6 * p["input_per_million_usd"] + tokens_out / 1e6 * p["output_per_million_usd"]


def run_eval(model: str | None = None, retrieval: str = "full", task_ids: list[str] | None = None,
             sleep_s: float = config.EVAL_SLEEP_S, resume: bool = False, run_name: str | None = None,
             verbose: bool = True) -> dict:
    """Run every task once and return a summary dict (also saved under eval/results/)."""
    from agent.graph import build_graph
    from retrieval.pipeline import get_retriever

    model = model or config.AGENT_MODEL
    rcfg = RETRIEVAL_CONFIGS[retrieval]
    run_name = run_name or slug(f"{model}--{retrieval}")
    tasks = load_tasks(task_ids)
    retriever = get_retriever(rcfg)
    graph = build_graph(model, retriever)

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    run_file = RUNS_DIR / f"{run_name}.jsonl"
    done: dict[str, dict] = {}
    if resume and run_file.exists():
        for line in run_file.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done[r["id"]] = r
    elif run_file.exists():
        run_file.unlink()

    if verbose:
        print(f"\n=== {config.MODEL_LABELS.get(model, model)} | retrieval: {rcfg.name} | {len(tasks)} tasks ===")
    results: list[dict] = []
    aborted = None
    for i, task in enumerate(tasks):
        if task["id"] in done:
            results.append(done[task["id"]])
            continue
        try:
            result, messages = run_task(graph, task, run_name)
        except RateLimitAbort as exc:
            aborted = str(exc)
            print(f"\n!! Rate limit hit on {task['id']} — stopping. Re-run with --resume later.\n   {aborted}")
            break
        results.append(result)
        with run_file.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
        if not result["passed"]:
            path = TRANSCRIPTS_DIR / run_name / f"{task['id']}.txt"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(format_transcript(task, messages, result), encoding="utf-8", newline="\n")
        if verbose:
            mark = "PASS" if result["passed"] else f"FAIL [{result['bucket']}]"
            print(f"  {task['id']} {task['category']:<19} {mark:<24} {result['latency_s']:>6.1f}s  "
                  f"{' → '.join(result['tools']) or '(no tools)'}")
        if i < len(tasks) - 1:
            time.sleep(sleep_s)

    summary = summarize(results, tasks, model, rcfg, run_name, aborted)
    config.write_json(config.RESULTS_DIR / f"{run_name}.json", summary)
    if verbose:
        print_summary(summary)
    return summary


def summarize(results: list[dict], tasks: list[dict], model: str, rcfg, run_name: str, aborted: str | None) -> dict:
    from retrieval.pipeline import get_retriever

    pricing = load_pricing()
    n = len(results)
    retrieval = evaluate_retrieval(tasks, get_retriever(rcfg))
    hits = [r["agent_retrieval_hit"] for r in results if r["agent_retrieval_hit"] is not None]
    costs = [task_cost(model, r["tokens_in"], r["tokens_out"], pricing) for r in results]
    buckets: dict[str, list[str]] = {}
    for r in results:
        if not r["passed"]:
            buckets.setdefault(r["bucket"], []).append(r["id"])
    return {
        "run": run_name, "model": model, "model_label": config.MODEL_LABELS.get(model, model),
        "provider": config.PROVIDER, "retrieval": rcfg.name,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "complete": aborted is None and n == len(tasks), "aborted_reason": aborted,
        "n_tasks": n, "n_total_tasks": len(tasks),
        "pass_rate": (sum(r["passed"] for r in results) / n) if n else 0.0,
        "passed": [r["id"] for r in results if r["passed"]],
        "failure_buckets": buckets,
        "retrieval_metrics": {k: round(v, 3) for k, v in retrieval["avg"].items()},
        "agent_retrieval_hit_rate": (sum(hits) / len(hits)) if hits else None,
        "avg_latency_s": (sum(r["latency_s"] for r in results) / n) if n else 0.0,
        "avg_tokens_in": (sum(r["tokens_in"] for r in results) / n) if n else 0,
        "avg_tokens_out": (sum(r["tokens_out"] for r in results) / n) if n else 0,
        "avg_list_price_cost_usd": (sum(costs) / n) if n and None not in costs else None,
        "results": results,
    }


def print_summary(s: dict) -> None:
    m = s["retrieval_metrics"]
    cost = s["avg_list_price_cost_usd"]
    print("\n" + "-" * 72)
    print(f"Task completion: {s['pass_rate']:.0%} ({len(s['passed'])}/{s['n_tasks']})"
          + ("" if s["complete"] else f"  [INCOMPLETE: {s['n_tasks']}/{s['n_total_tasks']} tasks ran]"))
    print(f"Retrieval (policy_query): P@3 {m['precision@3']:.3f} | R@3 {m['recall@3']:.3f} | "
          f"MRR {m['mrr']:.3f} | nDCG@3 {m['ndcg@3']:.3f}")
    if s["agent_retrieval_hit_rate"] is not None:
        print(f"Agent's own searches found a labelled chunk: {s['agent_retrieval_hit_rate']:.0%}")
    print(f"Avg latency {s['avg_latency_s']:.1f}s | avg tokens in/out {s['avg_tokens_in']:.0f}/{s['avg_tokens_out']:.0f}"
          + (f" | list-price cost/task ${cost:.5f} (free tier: $0)" if cost is not None else ""))
    if s["failure_buckets"]:
        print("Failures by bucket: " + "; ".join(f"{b}: {', '.join(ids)}" for b, ids in s["failure_buckets"].items()))
        print(f"Transcripts: {TRANSCRIPTS_DIR / s['run']}")
    print("-" * 72)


def append_regression_log(s: dict, note: str) -> None:
    if not REGRESSION_LOG.exists():
        REGRESSION_LOG.write_text(REGRESSION_LOG_HEADER, encoding="utf-8", newline="\n")
    fails = "; ".join(f"{b}: {', '.join(ids)}" for b, ids in s["failure_buckets"].items()) or "none"
    row = (f"| {datetime.now():%Y-%m-%d %H:%M} | {note} | {s['model_label']} + {s['retrieval']} | "
           f"{s['pass_rate']:.0%} ({len(s['passed'])}/{s['n_tasks']}) | {s['retrieval_metrics']['ndcg@3']:.3f} | "
           f"failures — {fails} |\n")
    with REGRESSION_LOG.open("a", encoding="utf-8", newline="\n") as f:
        f.write(row)
    print(f"Appended to {REGRESSION_LOG}")


REGRESSION_LOG_HEADER = """# Regression log

One row per full-suite run (`uv run python -m eval.harness --log "what changed"`).
Each fix is followed by a re-run of the **whole** task set, so anything it broke elsewhere shows up.

| Date | Version / change | Config | Pass rate | nDCG@3 | Notes |
|---|---|---|---|---|---|
"""


def slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9.]+", "-", text).strip("-").lower()


def main() -> None:
    parser = argparse.ArgumentParser(description="τ-bench-style task-completion eval")
    parser.add_argument("--model", default=None, help=f"LLM to evaluate (default {config.AGENT_MODEL})")
    parser.add_argument("--retrieval", default="full", choices=list(RETRIEVAL_CONFIGS))
    parser.add_argument("--tasks", default=None, help="comma-separated task ids, e.g. T01,T05")
    parser.add_argument("--sleep", type=float, default=config.EVAL_SLEEP_S, help="seconds between tasks")
    parser.add_argument("--resume", action="store_true", help="skip tasks already finished in this run")
    parser.add_argument("--log", default=None, metavar="NOTE", help="append this run to eval/regression_log.md")
    args = parser.parse_args()

    config.require_api_key()
    try:
        summary = run_eval(args.model, args.retrieval, args.tasks.split(",") if args.tasks else None,
                           args.sleep, args.resume)
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
    config.write_json(config.RESULTS_DIR / "latest.json", summary)
    if args.log:
        if summary["complete"]:
            append_regression_log(summary, args.log)
        else:
            print("Run incomplete, so it was not added to the regression log. Finish it with --resume.")


if __name__ == "__main__":
    main()
