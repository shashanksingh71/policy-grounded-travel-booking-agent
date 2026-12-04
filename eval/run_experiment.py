"""Part 7: run the same harness under several model/retrieval configurations and compare.

    uv run python -m eval.run_experiment                  # every configuration
    uv run python -m eval.run_experiment --configs 1,2    # a subset (numbers from --list)
    uv run python -m eval.run_experiment --resume         # continue after a rate limit
    uv run python -m eval.run_experiment --list

For each configuration it logs pass rate, retrieval nDCG@3, tokens, list-price cost and latency
per task, then writes eval/results/experiments.json and experiments.md (a table ready for the
README). It also prints the retrieval-only ablation (no LLM calls), which isolates what each
retrieval stage contributes.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from eval.harness import RETRIEVAL_CONFIGS, load_tasks, run_eval, slug  # noqa: E402

# (model, retrieval config key). Row 1 is the default configuration; the others change one thing each.
CONFIGS = [
    (config.AGENT_MODEL, "full"),
    (config.COMPARE_MODEL, "full"),
    (config.SMALL_MODEL, "full"),
    (config.AGENT_MODEL, "no-rerank"),
    (config.AGENT_MODEL, "vector-only"),
    (config.AGENT_MODEL, "no-context"),
]


def run_experiment(tasks: list[dict], model_name: str, retrieval: str = "full", **kw) -> dict:
    """The guide's run_experiment(): time the harness for one configuration."""
    start = time.time()
    summary = run_eval(model_name, retrieval, [t["id"] for t in tasks],
                       run_name=slug(f"exp-{model_name}--{retrieval}"), **kw)
    summary["wall_clock_s"] = round(time.time() - start, 1)
    return summary


def markdown_table(summaries: list[dict]) -> str:
    lines = ["| Config | Pass rate | Retrieval nDCG@3 | Agent search hit-rate | Avg tokens in/out | "
             "Avg cost/task (list price) | Avg latency |",
             "|---|---|---|---|---|---|---|"]
    for s in summaries:
        cost = s["avg_list_price_cost_usd"]
        cost_txt = f"${cost:.5f} (free tier: $0)" if cost is not None else "$0 (free tier)"
        hit = s["agent_retrieval_hit_rate"]
        status = "" if s["complete"] else f" ⚠ {s['n_tasks']}/{s['n_total_tasks']} tasks"
        lines.append(
            f"| {s['model_label']} + {s['retrieval']}{status} | {s['pass_rate']:.0%} ({len(s['passed'])}/{s['n_tasks']}) | "
            f"{s['retrieval_metrics']['ndcg@3']:.3f} | {'' if hit is None else f'{hit:.0%}'} | "
            f"{s['avg_tokens_in']:.0f} / {s['avg_tokens_out']:.0f} | {cost_txt} | {s['avg_latency_s']:.1f}s |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Model / retrieval sweep (Part 7)")
    parser.add_argument("--configs", default=None, help="comma-separated config numbers (see --list)")
    parser.add_argument("--tasks", default=None, help="comma-separated task ids")
    parser.add_argument("--sleep", type=float, default=config.EVAL_SLEEP_S)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    if args.list:
        for i, (m, r) in enumerate(CONFIGS, 1):
            print(f"{i}. {config.MODEL_LABELS.get(m, m)} + {RETRIEVAL_CONFIGS[r].name}")
        return

    config.require_api_key()
    chosen = [CONFIGS[int(i) - 1] for i in args.configs.split(",")] if args.configs else CONFIGS
    tasks = load_tasks(args.tasks.split(",") if args.tasks else None)

    summaries = []
    for model, retrieval in chosen:
        s = run_experiment(tasks, model, retrieval, sleep_s=args.sleep, resume=args.resume)
        summaries.append(s)
        if not s["complete"]:
            print("Stopping the sweep: the last configuration did not finish (rate limit?). "
                  "Re-run with --resume to continue where it stopped.")
            break

    # Merge with earlier runs, so `--configs 2` updates one row without losing the others.
    exp_file = config.RESULTS_DIR / "experiments.json"
    merged = {s["run"]: s for s in (json.loads(exp_file.read_text(encoding="utf-8")) if exp_file.exists() else [])}
    for s in summaries:
        merged[s["run"]] = {k: v for k, v in s.items() if k != "results"}
    order = [slug(f"exp-{m}--{r}") for m, r in CONFIGS]
    summaries = sorted(merged.values(), key=lambda s: order.index(s["run"]) if s["run"] in order else 99)
    table = markdown_table(summaries)
    config.write_json(exp_file, summaries)
    (config.RESULTS_DIR / "experiments.md").write_text(
        f"# Model / retrieval comparison\n\nTasks: {len(tasks)}. Provider: {config.PROVIDER}.\n\n{table}\n",
        encoding="utf-8", newline="\n")
    print("\n" + table)
    print(f"\nSaved {config.RESULTS_DIR / 'experiments.md'}")


if __name__ == "__main__":
    main()
